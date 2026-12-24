"""
Mini-Llama Inference Lab — E3: Static KV Cache + CUDA Graphs Decode!
Eliminates the ~13ms/step Python kernel-launch overhead discovered in E0-E2 by capturing
the entire 16-layer decode step into a single torch.cuda.CUDAGraph replay.
Verifies 100% greedy token parity (E0 == E3) before benchmarking.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from inference_engines import load_base_125m, generate_timed, apply_rope

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


class CUDAGraphDecoder:
    """Captures the 16-layer single-token decode step with fixed-shape Static KV Cache + attention mask."""

    def __init__(self, model, batch_size: int, max_seq_len: int, device: torch.device, dtype: torch.dtype):
        self.model = model
        self.B = batch_size
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        cfg = model.cfg
        self.n_layers = cfg.n_layer
        self.head_dim = cfg.n_embd // cfg.n_head

        self.k_cache = torch.zeros((cfg.n_layer, batch_size, cfg.n_kv_head, max_seq_len, self.head_dim), device=device, dtype=dtype)
        self.v_cache = torch.zeros((cfg.n_layer, batch_size, cfg.n_kv_head, max_seq_len, self.head_dim), device=device, dtype=dtype)
        self.attn_mask = torch.zeros((1, 1, 1, max_seq_len), device=device, dtype=torch.bool)
        self.static_tok = torch.zeros((batch_size, 1), device=device, dtype=torch.long)
        self.static_pos = torch.zeros((1,), device=device, dtype=torch.long)
        self.rope_cos = model.rope_cos.to(device=device, dtype=dtype)
        self.rope_sin = model.rope_sin.to(device=device, dtype=dtype)
        self.static_nxt = torch.zeros((batch_size, 1), device=device, dtype=torch.long)

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s):
            self.attn_mask[..., 0] = True
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream(device=device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step()

    @torch.no_grad()
    def _decode_step(self):
        B = self.B
        x = self.model.token_embedding(self.static_tok)  # (B, 1, C)
        cos = self.rope_cos.index_select(0, self.static_pos)  # (1, head_dim)
        sin = self.rope_sin.index_select(0, self.static_pos)  # (1, head_dim)

        for layer_idx, blk in enumerate(self.model.blocks):
            h = blk.norm1(x)
            attn = blk.attn
            q = attn.q_proj(h).view(B, 1, attn.n_head, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            self.k_cache[layer_idx].index_copy_(2, self.static_pos, k)
            self.v_cache[layer_idx].index_copy_(2, self.static_pos, v)
            k_full = self.k_cache[layer_idx]
            v_full = self.v_cache[layer_idx]

            if attn.n_rep > 1:
                S = self.max_seq_len
                k_exp = k_full.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, S, attn.head_dim).reshape(B, attn.n_head, S, attn.head_dim)
                v_exp = v_full.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, S, attn.head_dim).reshape(B, attn.n_head, S, attn.head_dim)
            else:
                k_exp, v_exp = k_full, v_full

            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=self.attn_mask, is_causal=False)
            y = y.transpose(1, 2).contiguous().view(B, 1, -1)
            x = x + attn.o_proj(y)
            x = x + blk.ffn(blk.norm2(x))

        logits = self.model.lm_head(self.model.norm_f(x))[:, -1, :]
        self.static_nxt.copy_(logits.argmax(dim=-1, keepdim=True))

    @torch.no_grad()
    def generate_timed(self, prompt: torch.Tensor, max_new_tokens: int):
        B, T0 = prompt.shape
        assert B == self.B and T0 + max_new_tokens <= self.max_seq_len
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        self.attn_mask.zero_()
        self.attn_mask[..., :T0] = True

        # Prefill into static KV cache
        x = self.model.token_embedding(prompt)
        cos = self.rope_cos[:T0]
        sin = self.rope_sin[:T0]
        for layer_idx, blk in enumerate(self.model.blocks):
            h = blk.norm1(x)
            attn = blk.attn
            q = attn.q_proj(h).view(B, T0, attn.n_head, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(B, T0, attn.n_kv_head, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(B, T0, attn.n_kv_head, attn.head_dim).transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            self.k_cache[layer_idx, :, :, :T0, :] = k
            self.v_cache[layer_idx, :, :, :T0, :] = v
            if attn.n_rep > 1:
                k_exp = k.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T0, attn.head_dim).reshape(B, attn.n_head, T0, attn.head_dim)
                v_exp = v.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T0, attn.head_dim).reshape(B, attn.n_head, T0, attn.head_dim)
            else:
                k_exp, v_exp = k, v
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(T0 > 1))
            y = y.transpose(1, 2).contiguous().view(B, T0, -1)
            x = x + attn.o_proj(y)
            x = x + blk.ffn(blk.norm2(x))

        nxt = self.model.lm_head(self.model.norm_f(x))[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(self.device)
        t_first = time.perf_counter()
        ttft_ms = (t_first - t0) * 1000.0

        gen_tokens = [nxt.clone()]
        itl_ms = []
        t_prev = t_first
        for step in range(1, max_new_tokens):
            pos = T0 + step - 1
            self.static_tok.copy_(nxt)
            self.static_pos.fill_(pos)
            self.attn_mask[..., pos] = True
            self.graph.replay()
            nxt = self.static_nxt
            torch.cuda.synchronize(self.device)
            t_now = time.perf_counter()
            itl_ms.append((t_now - t_prev) * 1000.0)
            t_prev = t_now
            gen_tokens.append(nxt.clone())

        decode_sec = max(t_prev - t_first, 1e-6)
        peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        out_ids = torch.cat([prompt] + gen_tokens, dim=1)
        return out_ids, {
            "ttft_ms": round(ttft_ms, 2),
            "decode_tok_s": round(B * (max_new_tokens - 1) / decode_sec, 1),
            "itl_p50_ms": round(float(torch.tensor(itl_ms).median().item()), 3),
            "itl_p95_ms": round(float(torch.quantile(torch.tensor(itl_ms), 0.95).item()), 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }


def main():
    device = torch.device("cuda")
    model = load_base_125m(device="cuda", dtype=torch.float16)

    # 1. Parity test (E0 == E3)
    torch.manual_seed(42)
    p_test = torch.randint(10, 1000, (2, 32), device=device)
    out_e0, _ = generate_timed(model, p_test, max_new_tokens=24, mode="E0_baseline")
    dec_test = CUDAGraphDecoder(model, batch_size=2, max_seq_len=128, device=device, dtype=torch.float16)
    out_e3, _ = dec_test.generate_timed(p_test, max_new_tokens=24)
    parity = torch.equal(out_e0, out_e3)
    print(f"[Parity Check (FP16, 24 greedy tokens)] E0 == E3 (CUDA Graph): {parity}", flush=True)
    assert parity, "CUDA Graph greedy parity failed!"

    # 2. Benchmark E0 vs E3
    configs = [(1, 128, 64), (1, 512, 64), (4, 128, 64), (8, 128, 64), (8, 512, 64)]
    rows = []
    print(f"\n{'Config':14s} | {'E0 tok/s':>9s} | {'E3 tok/s':>9s} | {'Speedup':>8s} | {'E0 ITL':>8s} | {'E3 ITL':>8s} | {'VRAM(MB)':>8s}", flush=True)
    print("-" * 80, flush=True)
    for B, T, G in configs:
        torch.manual_seed(123)
        prompt = torch.randint(10, 30000, (B, T), device=device)
        # E0
        generate_timed(model, prompt, max_new_tokens=16, mode="E0_baseline")
        r0 = [generate_timed(model, prompt, max_new_tokens=G, mode="E0_baseline")[1] for _ in range(3)]
        e0 = {k: round(float(np.median([x[k] for x in r0])), 2) for k in r0[0]}
        # E3
        dec = CUDAGraphDecoder(model, batch_size=B, max_seq_len=T + G, device=device, dtype=torch.float16)
        dec.generate_timed(prompt, max_new_tokens=16)
        r3 = [dec.generate_timed(prompt, max_new_tokens=G)[1] for _ in range(3)]
        e3 = {k: round(float(np.median([x[k] for x in r3])), 2) for k in r3[0]}
        sp = round(e3["decode_tok_s"] / e0["decode_tok_s"], 2)
        rows.append({"batch": B, "prompt_len": T, "gen_len": G, "E0": e0, "E3_cudagraph": e3, "speedup": sp})
        print(
            f"B={B:<2d} T={T:<3d}     | {e0['decode_tok_s']:9.1f} | {e3['decode_tok_s']:9.1f} | {sp:7.2f}x | {e0['itl_p50_ms']:7.2f}ms | {e3['itl_p50_ms']:7.2f}ms | {e3['peak_vram_mb']:8.1f}",
            flush=True,
        )

    out_json = ROOT / "results_e3_cudagraph.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
