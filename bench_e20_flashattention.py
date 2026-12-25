"""
Mini-Llama Inference Lab — E20: FlashAttention from Scratch (Causal + GQA for Mini-Llama3-125M)
Implements & benchmarks:
  - E20a: Naive PyTorch Causal Attention (materializes O(T^2) attention matrix in DRAM)
  - E20b: PyTorch SDPA (Flash/MemEfficient backend reference)
  - E20d: Custom Triton FlashAttention (Online Softmax in SRAM, zero O(T^2) DRAM matrix,
          Causal Masking, native GQA head mapping 12Q / 4KV without K/V expansion!)

Benchmarks across Mini-Llama3-125M Prefill shapes (H_q=12, H_kv=4, D=64, FP16):
  B in {1, 4, 8}, T in {128, 512, 1024}
Measures latency (ms), Peak Allocated VRAM (MiB), and max_abs_err vs. FP32 reference!
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


@triton.jit
def _flash_attn_causal_gqa_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    H_Q, H_KV, T,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Custom Triton Causal FlashAttention with Online Softmax & native GQA (no K/V repeat!)."""
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H_Q
    off_hq = off_bh % H_Q
    off_hkv = off_hq // (H_Q // H_KV)  # Native GQA mapping: 3 Q heads share 1 KV head

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q_ptr + off_b * stride_qb + off_hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

    # Online Softmax running statistics in FP32 registers
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal upper bound: only iterate K/V tiles up to the end of this Q block!
    hi = tl.minimum(T, (start_m + 1) * BLOCK_M)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + off_b * stride_kb + off_hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + off_b * stride_vb + off_hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd

        k = tl.load(k_ptrs, mask=offs_n[:, None] < T, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < T, other=0.0)

        # S = Q @ K^T * scale  (Tensor Core tl.dot)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        causal_mask = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)
        qk = tl.where(causal_mask, qk, -float("inf"))

        # Online Softmax update: m_new = max(m_i, rowmax(qk))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_ij

    out = (acc / l_i[:, None]).to(tl.float16)
    o_ptrs = Out_ptr + off_b * stride_ob + off_hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out, mask=offs_m[:, None] < T)


def triton_flash_attn_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, H_Q, T, D = q.shape
    H_KV = k.shape[1]
    out = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(T, BLOCK_M), B * H_Q)
    _flash_attn_causal_gqa_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H_Q, H_KV, T,
        1.0 / math.sqrt(D),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        num_warps=4, num_stages=2,
    )
    return out


def naive_causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, H_Q, T, D = q.shape
    n_rep = H_Q // k.shape[1]
    k_exp = k.unsqueeze(2).expand(B, k.shape[1], n_rep, T, D).reshape(B, H_Q, T, D)
    v_exp = v.unsqueeze(2).expand(B, v.shape[1], n_rep, T, D).reshape(B, H_Q, T, D)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(D)
    mask = torch.triu(torch.ones((T, T), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, v_exp)


def sdpa_causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, H_Q, T, D = q.shape
    n_rep = H_Q // k.shape[1]
    k_exp = k.unsqueeze(2).expand(B, k.shape[1], n_rep, T, D).reshape(B, H_Q, T, D)
    v_exp = v.unsqueeze(2).expand(B, v.shape[1], n_rep, T, D).reshape(B, H_Q, T, D)
    return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)


def bench_ms_vram(fn, warmup=20, iters=80):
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
    vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return round(ms, 4), round(vram_mib, 1)


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    H_Q, H_KV, D = 12, 4, 64  # Mini-Llama3-125M exact GQA config
    configs = [(1, 128), (1, 512), (1, 1024), (4, 512), (8, 512), (8, 1024)]
    rows = []

    print(f"=== E20: FlashAttention from Scratch (Causal GQA 12Q/4KV, D=64, FP16) on {torch.cuda.get_device_name(0)} ===")
    print(f"{'Config':12s} | {'Naive(ms)':>9s} | {'SDPA(ms)':>9s} | {'TritonFA':>9s} | {'vs Naive':>8s} | {'VRAM Naive->FA':>16s} | {'MaxErr':>8s}")
    print("-" * 88)

    for B, T in configs:
        q = torch.randn((B, H_Q, T, D), device=device, dtype=torch.float16) * 0.5
        k = torch.randn((B, H_KV, T, D), device=device, dtype=torch.float16) * 0.5
        v = torch.randn((B, H_KV, T, D), device=device, dtype=torch.float16) * 0.5

        ref = naive_causal_gqa(q, k, v)
        tri = triton_flash_attn_gqa(q, k, v)
        max_err = (tri - ref).abs().max().item()

        t_naive, v_naive = bench_ms_vram(lambda: naive_causal_gqa(q, k, v))
        t_sdpa, v_sdpa = bench_ms_vram(lambda: sdpa_causal_gqa(q, k, v))
        t_tri, v_tri = bench_ms_vram(lambda: triton_flash_attn_gqa(q, k, v))
        sp = round(t_naive / t_tri, 2)

        rows.append({
            "B": B, "T": T,
            "naive_ms": t_naive, "sdpa_ms": t_sdpa, "triton_fa_ms": t_tri,
            "speedup_vs_naive": sp, "triton_vs_sdpa": round(t_sdpa / t_tri, 2),
            "vram_naive_mib": v_naive, "vram_triton_mib": v_tri,
            "max_abs_err": round(max_err, 5),
        })
        print(
            f"B={B:<2d} T={T:<4d}  | {t_naive:8.3f}ms | {t_sdpa:8.3f}ms | {t_tri:8.3f}ms | {sp:7.2f}x | "
            f"{v_naive:6.1f} -> {v_tri:5.1f}MiB | {max_err:8.2e}"
        )

    out_path = ROOT / "results_e20_flashattention.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0), "gqa": "12Q/4KV, D=64", "results": rows}, f, indent=2)

    # Plot latency comparison
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(rows))
    w = 0.26
    ax.bar(x - w, [r["naive_ms"] for r in rows], w, color="#d62728", label="E20a Naive Attention (O(T²) DRAM)")
    ax.bar(x, [r["sdpa_ms"] for r in rows], w, color="#7f7f7f", label="PyTorch SDPA")
    ax.bar(x + w, [r["triton_fa_ms"] for r in rows], w, color="#1f77b4", label="E20d Custom Triton FlashAttention (GQA)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={r['B']}\nT={r['T']}" for r in rows], fontsize=9)
    ax.set_ylabel("Latency (ms) ↓")
    ax.set_title("E20: Custom Triton Causal GQA FlashAttention vs. Naive & PyTorch SDPA (Mini-Llama3-125M)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e20_flashattention.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_e20_flashattention.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_e20_flashattention.png")


if __name__ == "__main__":
    main()
