"""
Mini-Llama Inference Lab — E20g: End-to-End 125M Prefill TTFT with Custom Triton GQA FlashAttention!
Compares full 16-layer Mini-Llama3-125M Prefill (TTFT & Prefill tok/s, FP16) using:
  - PyTorch SDPA (with K/V expansion 4 -> 12 heads)
  - Custom Triton Causal GQA FlashAttention (native 12Q/4KV, zero K/V expansion)
across (B=1, T=512), (B=4, T=512), (B=8, T=512), (B=8, T=1024).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference_engines import load_base_125m, apply_rope
from bench_e20_flashattention import triton_flash_attn_gqa

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def prefill_forward(model, prompt: torch.Tensor, use_triton_fa: bool) -> torch.Tensor:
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
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if use_triton_fa:
            y = triton_flash_attn_gqa(q, k, v)
        else:
            if attn.n_rep > 1:
                k = k.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T, attn.head_dim).reshape(B, attn.n_head, T, attn.head_dim)
                v = v.unsqueeze(2).expand(B, attn.n_kv_head, attn.n_rep, T, attn.head_dim).reshape(B, attn.n_head, T, attn.head_dim)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        x = x + attn.o_proj(y)
        x = x + blk.ffn(blk.norm2(x))

    return model.lm_head(model.norm_f(x))[:, -1, :]


def bench_ms(fn, warmup=10, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        s[i].record()
        fn()
        e[i].record()
    torch.cuda.synchronize()
    return float(np.median([a.elapsed_time(b) for a, b in zip(s, e)]))


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = load_base_125m(device="cuda", dtype=torch.float16)

    configs = [(1, 512), (4, 512), (8, 512), (8, 1024)]
    rows = []
    print("=== E20g: End-to-End 16-Layer Mini-Llama3-125M Prefill TTFT (SDPA vs. Custom Triton GQA FlashAttention) ===")
    print(f"{'Config':12s} | {'SDPA TTFT':>10s} | {'TritonFA TTFT':>13s} | {'Speedup':>8s} | {'Prefill tok/s':>14s} | {'Top1 Match':>10s}")
    print("-" * 82)

    for B, T in configs:
        p = torch.randint(10, 30000, (B, T), device=device)
        l_sdpa = prefill_forward(model, p, False)
        l_tri = prefill_forward(model, p, True)
        top1 = round(100.0 * float((l_sdpa.argmax(-1) == l_tri.argmax(-1)).float().mean().item()), 1)

        t_sdpa = bench_ms(lambda: prefill_forward(model, p, False))
        t_tri = bench_ms(lambda: prefill_forward(model, p, True))
        sp = round(t_sdpa / t_tri, 3)
        tok_s = round((B * T) / (t_tri * 1e-3), 0)

        rows.append({
            "B": B, "T": T,
            "sdpa_ttft_ms": round(t_sdpa, 2),
            "triton_fa_ttft_ms": round(t_tri, 2),
            "speedup": sp,
            "triton_prefill_tok_s": tok_s,
            "top1_match_pct": top1,
        })
        print(f"B={B:<2d} T={T:<4d}  | {t_sdpa:8.2f}ms | {t_tri:11.2f}ms | {sp:7.3f}x | {tok_s:14.0f} | {top1:9.1f}%")

    out_path = ROOT / "results_e20g_prefill_e2e.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
