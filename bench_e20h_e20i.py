"""
Mini-Llama Inference Lab — E20h (Fair SDPA Comparison) & E20i (Last-Token-Only LM Head)
  - E20h isolates K/V expansion overhead:
      SDPA (expand inside) vs. SDPA (pre-expanded) vs. SDPA (enable_gqa=True) vs. Custom Triton FA
  - E20i measures 16-layer Prefill latency & VRAM savings when computing lm_head ONLY on x[:, -1:, :]
    instead of all B*T tokens (saving 500 MiB & 402.7 -> 0.39 GFLOPs at B=8, T=1024!).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference_engines import load_base_125m, apply_rope
from bench_e20_flashattention import triton_flash_attn_gqa

ROOT = Path(__file__).resolve().parent


def bench_ms_vram(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        s[i].record()
        fn()
        e[i].record()
    torch.cuda.synchronize()
    ms = float(np.median([a.elapsed_time(b) for a, b in zip(s, e)]))
    vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return round(ms, 3), round(vram, 1)


@torch.no_grad()
def prefill_16l(model, prompt: torch.Tensor, last_token_only: bool, use_triton_fa: bool) -> torch.Tensor:
    B, T = prompt.shape
    x = model.token_embedding(prompt)
    cos = model.rope_cos[:T].to(device=prompt.device, dtype=x.dtype)
    sin = model.rope_sin[:T].to(device=prompt.device, dtype=x.dtype)
    for blk in model.blocks:
        h = blk.norm1(x)
        attn = blk.attn
        q = attn.q_proj(h).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2).contiguous()
        k = attn.k_proj(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2).contiguous()
        v = attn.v_proj(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2).contiguous()
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if use_triton_fa:
            y = triton_flash_attn_gqa(q, k, v)
        else:
            k_e = k.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T, attn.head_dim).reshape(B, attn.n_head, T, attn.head_dim)
            v_e = v.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T, attn.head_dim).reshape(B, attn.n_head, T, attn.head_dim)
            y = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)
        x = x + attn.o_proj(y.transpose(1, 2).contiguous().view(B, T, -1))
        x = x + blk.ffn(blk.norm2(x))
    if last_token_only:
        return model.lm_head(model.norm_f(x[:, -1:, :]))[:, -1, :]
    return model.lm_head(model.norm_f(x))[:, -1, :]


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    H_Q, H_KV, D = 12, 4, 64

    print("=== [E20h] Fair Single-Layer SDPA vs. Custom Triton GQA FlashAttention (D=64, FP16) ===")
    e20h = []
    for B, T in [(1, 1024), (8, 1024)]:
        q = torch.randn((B, H_Q, T, D), device=device, dtype=torch.float16)
        k = torch.randn((B, H_KV, T, D), device=device, dtype=torch.float16)
        v = torch.randn((B, H_KV, T, D), device=device, dtype=torch.float16)
        k_pre = k.unsqueeze(2).expand(B, H_KV, 3, T, D).reshape(B, H_Q, T, D).contiguous()
        v_pre = v.unsqueeze(2).expand(B, H_KV, 3, T, D).reshape(B, H_Q, T, D).contiguous()

        t_exp, _ = bench_ms_vram(lambda: F.scaled_dot_product_attention(
            q, k.unsqueeze(2).expand(B, H_KV, 3, T, D).reshape(B, H_Q, T, D),
            v.unsqueeze(2).expand(B, H_KV, 3, T, D).reshape(B, H_Q, T, D), is_causal=True))
        t_pre, _ = bench_ms_vram(lambda: F.scaled_dot_product_attention(q, k_pre, v_pre, is_causal=True))
        t_gqa, _ = bench_ms_vram(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        t_tri, _ = bench_ms_vram(lambda: triton_flash_attn_gqa(q, k, v))

        row = {"B": B, "T": T, "sdpa_expand_ms": t_exp, "sdpa_preexp_ms": t_pre, "sdpa_enable_gqa_ms": t_gqa, "triton_fa_ms": t_tri}
        e20h.append(row)
        print(f"  B={B} T={T} | SDPA(expand)={t_exp:.3f}ms | SDPA(pre-exp)={t_pre:.3f}ms | SDPA(enable_gqa)={t_gqa:.3f}ms | TritonFA={t_tri:.3f}ms")

    print("\n=== [E20i] 16-Layer Prefill: Full-Seq LM Head vs. Last-Token-Only LM Head ===")
    model = load_base_125m(device="cuda", dtype=torch.float16)
    e20i = []
    for B, T in [(1, 512), (4, 512), (8, 512), (8, 1024)]:
        p = torch.randint(10, 30000, (B, T), device=device)
        t_full, v_full = bench_ms_vram(lambda: prefill_16l(model, p, False, True), warmup=8, iters=25)
        t_last, v_last = bench_ms_vram(lambda: prefill_16l(model, p, True, True), warmup=8, iters=25)
        sp = round(t_full / t_last, 2)
        row = {"B": B, "T": T, "full_lmhead_ms": t_full, "last_tok_ms": t_last, "speedup": sp, "vram_full_mib": v_full, "vram_last_mib": v_last}
        e20i.append(row)
        print(f"  B={B} T={T:4d} | Full={t_full:5.2f}ms ({v_full:6.1f}MiB) -> LastTok={t_last:5.2f}ms ({v_last:5.1f}MiB) | Speedup={sp:4.2f}x")

    out_path = ROOT / "results_e20h_e20i.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"e20h_fair_sdpa": e20h, "e20i_last_token_lmhead": e20i}, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
