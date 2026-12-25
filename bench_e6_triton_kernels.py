"""
E6 Benchmark: Custom Triton GPU Kernels (Fused RMSNorm & Fused SwiGLU) vs. PyTorch Eager
on NVIDIA GeForce RTX 4070 Ti (Peak DRAM Bandwidth = 504.2 GB/s, GDDR6X).

Measures:
  - Numerical parity (max abs error vs. PyTorch FP32 reference, with random weights)
  - Kernel latency (us, p50) across decode (M=1, 8, 32) and prefill (M=512, 2048, 8192) shapes
  - Effective DRAM Bandwidth (GB/s) & % of RTX 4070 Ti theoretical peak (504.2 GB/s)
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

from triton_kernels import triton_vector_add, triton_rmsnorm, triton_swiglu

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RTX_4070_TI_PEAK_BW_GBS = 504.2  # 192-bit GDDR6X @ 21 Gbps


def eager_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(x.dtype) * w


def eager_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def bench_cuda_us(fn, warmup: int = 50, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return float(np.median(times_ms) * 1000.0)  # microseconds


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    print(f"GPU: {torch.cuda.get_device_name(0)} (Theoretical Peak BW: {RTX_4070_TI_PEAK_BW_GBS} GB/s)\n")

    # 1. Phase 1 Parity: Vector Add
    a = torch.randn(100_000, device=device, dtype=torch.float16)
    b = torch.randn(100_000, device=device, dtype=torch.float16)
    v_err = (triton_vector_add(a, b) - (a + b)).abs().max().item()
    print(f"[Phase 1] Triton Vector Add max_abs_err = {v_err:.2e}")

    # 2. Phase 2: Fused RMSNorm (Mini-Llama3-125M hidden_dim = 768)
    D = 768
    w = torch.randn(D, device=device, dtype=torch.float16)
    rms_results = []
    print(f"\n[Phase 2] Fused RMSNorm (D={D}, FP16) — Eager PyTorch vs. Custom Triton")
    for M in [1, 8, 32, 512, 2048, 8192]:
        x = torch.randn(M, D, device=device, dtype=torch.float16)
        y_ref = eager_rmsnorm(x, w)
        y_tri = triton_rmsnorm(x, w)
        max_err = (y_tri - y_ref).abs().max().item()

        t_eager_us = bench_cuda_us(lambda: eager_rmsnorm(x, w))
        t_tri_us = bench_cuda_us(lambda: triton_rmsnorm(x, w))
        # Bytes transferred: read X (M*D*2) + read W (D*2) + write Y (M*D*2)
        bytes_moved = (2 * M * D + D) * 2
        bw_eager = bytes_moved / (t_eager_us * 1e-6) / 1e9
        bw_tri = bytes_moved / (t_tri_us * 1e-6) / 1e9
        speedup = t_eager_us / t_tri_us

        rms_results.append({
            "M": M,
            "D": D,
            "max_abs_err": round(max_err, 6),
            "eager_us": round(t_eager_us, 2),
            "triton_us": round(t_tri_us, 2),
            "speedup": round(speedup, 2),
            "eager_bw_gbs": round(bw_eager, 1),
            "triton_bw_gbs": round(bw_tri, 1),
            "pct_peak_bw": round(100.0 * bw_tri / RTX_4070_TI_PEAK_BW_GBS, 1),
        })
        print(
            f"  M={M:4d} | Eager={t_eager_us:6.1f}us ({bw_eager:5.1f} GB/s) | "
            f"Triton={t_tri_us:6.1f}us ({bw_tri:5.1f} GB/s, {100*bw_tri/RTX_4070_TI_PEAK_BW_GBS:4.1f}% peak) | "
            f"Speedup={speedup:4.2f}x | max_err={max_err:.2e}"
        )

    # 3. Phase 3: Fused SwiGLU (Mini-Llama3-125M ffn_dim = 2048)
    D_FF = 2048
    swiglu_results = []
    print(f"\n[Phase 3] Fused SwiGLU (D_FF={D_FF}, FP16) — Eager PyTorch vs. Custom Triton")
    for M in [1, 8, 32, 512, 2048, 8192]:
        g = torch.randn(M, D_FF, device=device, dtype=torch.float16)
        u = torch.randn(M, D_FF, device=device, dtype=torch.float16)
        y_ref = eager_swiglu(g, u)
        y_tri = triton_swiglu(g, u)
        max_err = (y_tri - y_ref).abs().max().item()

        t_eager_us = bench_cuda_us(lambda: eager_swiglu(g, u))
        t_tri_us = bench_cuda_us(lambda: triton_swiglu(g, u))
        # Bytes transferred: read gate + read up + write out = 3 * M * D_FF * 2 bytes
        bytes_moved = 3 * M * D_FF * 2
        bw_eager = bytes_moved / (t_eager_us * 1e-6) / 1e9
        bw_tri = bytes_moved / (t_tri_us * 1e-6) / 1e9
        speedup = t_eager_us / t_tri_us

        swiglu_results.append({
            "M": M,
            "D_FF": D_FF,
            "max_abs_err": round(max_err, 6),
            "eager_us": round(t_eager_us, 2),
            "triton_us": round(t_tri_us, 2),
            "speedup": round(speedup, 2),
            "eager_bw_gbs": round(bw_eager, 1),
            "triton_bw_gbs": round(bw_tri, 1),
            "pct_peak_bw": round(100.0 * bw_tri / RTX_4070_TI_PEAK_BW_GBS, 1),
        })
        print(
            f"  M={M:4d} | Eager={t_eager_us:6.1f}us ({bw_eager:5.1f} GB/s) | "
            f"Triton={t_tri_us:6.1f}us ({bw_tri:5.1f} GB/s, {100*bw_tri/RTX_4070_TI_PEAK_BW_GBS:4.1f}% peak) | "
            f"Speedup={speedup:4.2f}x | max_err={max_err:.2e}"
        )

    out_path = ROOT / "results_e6_triton_kernels.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu": torch.cuda.get_device_name(0),
                "peak_bw_gbs": RTX_4070_TI_PEAK_BW_GBS,
                "vector_add_max_err": v_err,
                "rmsnorm": rms_results,
                "swiglu": swiglu_results,
            },
            f,
            indent=2,
        )

    # Plot 2-panel Bandwidth vs. Batch Size (Memory Roofline)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ms = [r["M"] for r in rms_results]
    x = np.arange(len(ms))
    w_bar = 0.35

    for ax, res, title in zip(
        axes,
        [rms_results, swiglu_results],
        ["Fused RMSNorm (D=768, FP16)", "Fused SwiGLU (D_FF=2048, FP16)"],
    ):
        ax.bar(x - w_bar / 2, [r["eager_bw_gbs"] for r in res], w_bar, color="#7f7f7f", label="PyTorch Eager")
        ax.bar(x + w_bar / 2, [r["triton_bw_gbs"] for r in res], w_bar, color="#1f77b4", label="Custom Triton Kernel")
        ax.axhline(RTX_4070_TI_PEAK_BW_GBS, ls="--", color="#d62728", lw=1.5, label=f"RTX 4070 Ti Peak ({RTX_4070_TI_PEAK_BW_GBS} GB/s)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("Rows / Tokens (M)")
        ax.set_ylabel("Effective DRAM Bandwidth (GB/s)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle("E6: Custom Triton GPU Kernels — Effective Bandwidth vs. RTX 4070 Ti Peak DRAM", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e6_triton_roofline.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_e6_triton_roofline.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_e6_triton_roofline.png")


if __name__ == "__main__":
    main()
