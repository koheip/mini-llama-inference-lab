"""
Mini-Llama Inference Lab — E0 (Baseline), E1 (Static KV Cache), E2 (Static KV + Native GQA SDPA + FP16).
Loads our self-pretrained Mini-Llama3-125M checkpoint and verifies strict logit & greedy-generation parity.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MINI_LLM_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm")
sys.path.insert(0, str(MINI_LLM_DIR))

from pretrain_125m_ddp import MiniLlama3Scale, ScaleLlama3Config, apply_rope

DEFAULT_CKPT = MINI_LLM_DIR / "mini_llama3_ja_125m_base_fp16.pt"


def load_base_125m(ckpt_path: Path = DEFAULT_CKPT, device: str = "cuda", dtype: torch.dtype = torch.float16) -> MiniLlama3Scale:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ScaleLlama3Config(**raw["model_cfg"])
    cfg.grad_checkpoint = False
    model = MiniLlama3Scale(cfg)
    model.load_state_dict({k: v.to(dtype) for k, v in raw["model_state"].items()})
    model.to(device=device, dtype=dtype).eval()
    return model


class StaticKVCache:
    """Pre-allocated static KV cache eliminating per-step torch.cat allocations."""

    def __init__(self, n_layers: int, batch_size: int, n_kv_head: int, max_seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype):
        self.k_cache = torch.empty((n_layers, batch_size, n_kv_head, max_seq_len, head_dim), device=device, dtype=dtype)
        self.v_cache = torch.empty((n_layers, batch_size, n_kv_head, max_seq_len, head_dim), device=device, dtype=dtype)
        self.seq_len = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        T = k.size(2)
        self.k_cache[layer_idx, :, :, start_pos : start_pos + T, :] = k
        self.v_cache[layer_idx, :, :, start_pos : start_pos + T, :] = v
        return (
            self.k_cache[layer_idx, :, :, : start_pos + T, :],
            self.v_cache[layer_idx, :, :, : start_pos + T, :],
        )


@torch.no_grad()
def forward_e0_step(model: MiniLlama3Scale, idx: torch.Tensor, caches: list, start_pos: int):
    """E0: Current baseline using dynamic torch.cat KV cache + explicit GQA expand/reshape."""
    T = idx.size(1)
    x = model.token_embedding(idx)
    cos = model.rope_cos[start_pos : start_pos + T].to(x.dtype)
    sin = model.rope_sin[start_pos : start_pos + T].to(x.dtype)
    new_caches = []
    for i, blk in enumerate(model.blocks):
        x, c = blk(x, cos, sin, caches[i])
        new_caches.append(c)
    return model.lm_head(model.norm_f(x))[:, -1, :], new_caches


@torch.no_grad()
def forward_static_step(model: MiniLlama3Scale, idx: torch.Tensor, kv: StaticKVCache, start_pos: int, use_native_gqa: bool = False):
    """E1 (use_native_gqa=False) and E2 (use_native_gqa=True): Static KV cache + optional native GQA SDPA."""
    B, T = idx.shape
    x = model.token_embedding(idx)
    cos = model.rope_cos[start_pos : start_pos + T].to(x.dtype)
    sin = model.rope_sin[start_pos : start_pos + T].to(x.dtype)

    for layer_idx, blk in enumerate(model.blocks):
        h = blk.norm1(x)
        attn = blk.attn
        q = attn.q_proj(h).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k_full, v_full = kv.update(layer_idx, k, v, start_pos)

        is_causal = (T > 1) and (start_pos == 0)
        if use_native_gqa:
            y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=is_causal, enable_gqa=(attn.n_rep > 1))
        else:
            if attn.n_rep > 1:
                S = k_full.size(2)
                k_exp = k_full.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, S, attn.head_dim).reshape(B, attn.n_head, S, attn.head_dim)
                v_exp = v_full.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, S, attn.head_dim).reshape(B, attn.n_head, S, attn.head_dim)
            else:
                k_exp, v_exp = k_full, v_full
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        x = x + attn.o_proj(y)
        x = x + blk.ffn(blk.norm2(x))

    return model.lm_head(model.norm_f(x))[:, -1, :]


@torch.no_grad()
def generate_timed(model: MiniLlama3Scale, prompt: torch.Tensor, max_new_tokens: int, mode: str):
    """
    Run greedy generation and measure exact CUDA-synchronized TTFT, per-token ITL, throughput, and Peak VRAM.
    mode: 'E0_baseline' | 'E1_static_kv' | 'E2_static_gqa'
    """
    B, T0 = prompt.shape
    device = prompt.device
    dtype = next(model.parameters()).dtype
    cfg = model.cfg
    head_dim = cfg.n_embd // cfg.n_head

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    if mode == "E0_baseline":
        caches = [
            (torch.empty(B, cfg.n_kv_head, 0, head_dim, device=device, dtype=dtype),
             torch.empty(B, cfg.n_kv_head, 0, head_dim, device=device, dtype=dtype))
            for _ in range(cfg.n_layer)
        ]
        logits, caches = forward_e0_step(model, prompt, caches, start_pos=0)
    else:
        kv = StaticKVCache(cfg.n_layer, B, cfg.n_kv_head, T0 + max_new_tokens, head_dim, device, dtype)
        logits = forward_static_step(model, prompt, kv, start_pos=0, use_native_gqa=(mode == "E2_static_gqa"))

    nxt = logits.argmax(dim=-1, keepdim=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_first = time.perf_counter()
    ttft_ms = (t_first - t0) * 1000.0

    gen_tokens = [nxt]
    itl_ms = []
    t_prev = t_first
    for step in range(1, max_new_tokens):
        pos = T0 + step - 1
        if mode == "E0_baseline":
            logits, caches = forward_e0_step(model, nxt, caches, start_pos=pos)
        else:
            logits = forward_static_step(model, nxt, kv, start_pos=pos, use_native_gqa=(mode == "E2_static_gqa"))
        nxt = logits.argmax(dim=-1, keepdim=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_now = time.perf_counter()
        itl_ms.append((t_now - t_prev) * 1000.0)
        t_prev = t_now
        gen_tokens.append(nxt)

    decode_sec = max(t_prev - t_first, 1e-6)
    total_decode_toks = B * (max_new_tokens - 1)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    out_ids = torch.cat([prompt] + gen_tokens, dim=1)
    return out_ids, {
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_s": round(total_decode_toks / decode_sec, 1),
        "itl_p50_ms": round(float(torch.tensor(itl_ms).median().item()), 3) if itl_ms else 0.0,
        "itl_p95_ms": round(float(torch.quantile(torch.tensor(itl_ms), 0.95).item()), 3) if itl_ms else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
