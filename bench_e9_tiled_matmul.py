"""
Mini-Llama Inference Lab — E9: Tiled Matrix Multiplication (Tensor Core tl.dot + L2 Swizzling + Autotuning)
Compares our custom Triton Block-Tiled FP16 MatMul against NVIDIA cuBLAS (torch.matmul)
on RTX 4070 Ti (Ada Lovelace, FP16 Tensor Core Peak = 80.1 TFLOPS with FP32 accumulate).

Demonstrates:
  - 2D Block Tiling (BLOCK_M, BLOCK_N, BLOCK_K) in Shared Memory / Registers
  - L2 Cache Swizzling (GROUP_SIZE_M) to maximize L2 reuse across thread blocks
  - Tensor Core MMA via tl.dot(..., acc=acc) with FP32 accumulation
  - Software Pipelining (num_stages) & Triton Autotuning
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _tiled_matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(tl.float16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = C_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _tiled_matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c


def bench_ms(fn, warmup=25, iters=100) -> float:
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
    sizes = [512, 1024, 2048, 4096]
    rows = []

    print(f"=== E9: Custom Triton Tiled MatMul (Tensor Core tl.dot) vs. cuBLAS ({torch.cuda.get_device_name(0)}) ===", flush=True)
    print(f"{'Size (M=N=K)':14s} | {'cuBLAS TFLOPS':>14s} | {'Triton TFLOPS':>14s} | {'% of cuBLAS':>12s} | {'MaxErr':>9s}", flush=True)
    print("-" * 74, flush=True)

    for S in sizes:
        a = torch.randn((S, S), device=device, dtype=torch.float16) * 0.1
        b = torch.randn((S, S), device=device, dtype=torch.float16) * 0.1
        c_ref = torch.matmul(a, b)
        c_tri = triton_matmul(a, b)
        max_err = (c_tri - c_ref).abs().max().item()

        t_cublas = bench_ms(lambda: torch.matmul(a, b))
        t_triton = bench_ms(lambda: triton_matmul(a, b))
        flops = 2.0 * S * S * S
        tf_cublas = flops / (t_cublas * 1e-3) / 1e12
        tf_triton = flops / (t_triton * 1e-3) / 1e12
        pct = 100.0 * tf_triton / tf_cublas

        rows.append({
            "size": S,
            "cublas_ms": round(t_cublas, 3),
            "triton_ms": round(t_triton, 3),
            "cublas_tflops": round(tf_cublas, 1),
            "triton_tflops": round(tf_triton, 1),
            "pct_cublas": round(pct, 1),
            "max_abs_err": round(max_err, 5),
        })
        print(f"{S:4d}x{S:<4d}     | {tf_cublas:14.1f} | {tf_triton:14.1f} | {pct:11.1f}% | {max_err:9.2e}", flush=True)

    out_path = ROOT / "results_e9_tiled_matmul.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0), "results": rows}, f, indent=2)

    # Plot
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(sizes))
    w = 0.35
    ax.bar(x - w / 2, [r["cublas_tflops"] for r in rows], w, color="#7f7f7f", label="cuBLAS (torch.matmul)")
    ax.bar(x + w / 2, [r["triton_tflops"] for r in rows], w, color="#1f77b4", label="Custom Triton Tiled MatMul (tl.dot)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}×{s}" for s in sizes])
    ax.set_xlabel("Matrix Size (M = N = K, FP16)")
    ax.set_ylabel("Throughput (TFLOPS)")
    ax.set_title("E9: Custom Triton Tiled MatMul (Tensor Core + L2 Swizzling) vs. cuBLAS")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e9_tiled_matmul.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_e9_tiled_matmul.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_e9_tiled_matmul.png", flush=True)


if __name__ == "__main__":
    main()
