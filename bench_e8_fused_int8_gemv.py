"""
Mini-Llama Inference Lab — E8: Custom Triton Fused INT8 Weight-Only GEMV!
Eliminates E4's global-memory FP16 weight materialization by fusing:
    y_i = s_i * sum_j (x_j * Q_ij)
directly inside GPU registers/SRAM (single INT8 weight read from DRAM, FP32 accumulation).

Benchmarks:
  1. Single-layer microbenchmarks on all Mini-Llama3-125M projection shapes (B=1)
     comparing FP16 cuBLAS vs. E4 Unfused INT8 vs. E8 Custom Triton Fused INT8 GEMV.
  2. End-to-End Mini-Llama3-125M + CUDA Graphs (B=1, T=128, G=64):
     E4 Unfused INT8 vs. E8 Fused INT8 (+ Triton RMSNorm/SwiGLU) vs. E7c FP16.
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from inference_engines import load_base_125m
from bench_e3_cudagraph import CUDAGraphDecoder
from bench_e7_triton_integration import TritonRMSNorm, TritonSwiGLU

ROOT = Path(__file__).resolve().parent


@triton.jit
def _int8_gemv_kernel(
    X_ptr,       # (K,) FP16
    QW_ptr,      # (N, K) INT8 (row-major)
    S_ptr,       # (N,) FP16 per-output-channel scale
    Y_ptr,       # (N,) FP16
    N,
    K,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused INT8 Weight-Only GEMV for B=1: y[n] = scale[n] * sum_k x[k] * qw[n, k]."""
    pid_n = tl.program_id(0)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        x = tl.load(X_ptr + k_offsets, mask=k_mask, other=0.0).to(tl.float32)  # (BLOCK_K,)
        qw_ptrs = QW_ptr + n_offsets[:, None] * stride_wn + k_offsets[None, :] * stride_wk
        qw = tl.load(qw_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float32)  # (BLOCK_N, BLOCK_K)
        acc += tl.sum(qw * x[None, :], axis=1)

    scale = tl.load(S_ptr + n_offsets, mask=n_mask, other=0.0).to(tl.float32)
    y = (acc * scale).to(tl.float16)
    tl.store(Y_ptr + n_offsets, y, mask=n_mask)


def triton_int8_gemv(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fast B=1 Fused INT8 Weight-Only GEMV: x (..., K) -> y (..., N)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = qweight.shape[0]
    x_1d = x.contiguous().view(-1)
    assert x_1d.numel() == K, f"Expected B=1 (K={K}), got {x_1d.numel()}"
    y = torch.empty((N,), device=x.device, dtype=torch.float16)

    BLOCK_N = 16
    BLOCK_K = 256 if K >= 256 else 128
    grid = (triton.cdiv(N, BLOCK_N),)
    _int8_gemv_kernel[grid](
        x_1d,
        qweight,
        scale,
        y,
        N,
        K,
        qweight.stride(0),
        qweight.stride(1),
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return y.view(*orig_shape[:-1], N)


class UnfusedInt8Linear(nn.Module):
    """E4 baseline: materializes full FP16 weight in DRAM before F.linear."""
    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-6) / 127.0
        qw = torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8)
        self.register_buffer("qweight", qw)
        self.register_buffer("scale", scale.to(torch.float16))
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale[:, None].to(x.dtype)
        return F.linear(x, w, self.bias)


class FusedInt8Linear(nn.Module):
    """E8: Uses custom Triton Fused INT8 GEMV for B=1 decode, unfused fallback for prefill."""
    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-6) / 127.0
        qw = torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8)
        self.register_buffer("qweight", qw.contiguous())
        self.register_buffer("scale", scale.to(torch.float16).contiguous())
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == x.shape[-1]:  # B=1, T=1 decode
            out = triton_int8_gemv(x, self.qweight, self.scale)
            return out + self.bias if self.bias is not None else out
        w = self.qweight.to(x.dtype) * self.scale[:, None].to(x.dtype)
        return F.linear(x, w, self.bias)


def quantize_blocks(model, cls):
    m = copy.deepcopy(model)
    for blk in m.blocks:
        blk.attn.q_proj = cls(blk.attn.q_proj)
        blk.attn.k_proj = cls(blk.attn.k_proj)
        blk.attn.v_proj = cls(blk.attn.v_proj)
        blk.attn.o_proj = cls(blk.attn.o_proj)
        blk.ffn.w_gate = cls(blk.ffn.w_gate)
        blk.ffn.w_up = cls(blk.ffn.w_up)
        blk.ffn.w_down = cls(blk.ffn.w_down)
    return m


def bench_us(fn, warmup=50, iters=300):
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
    return float(np.median([a.elapsed_time(b) for a, b in zip(s, e)]) * 1000.0)


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Single-Layer Microbenchmarks (B=1)
    shapes = [
        ("Q/O Proj", 768, 768),
        ("K/V Proj", 768, 256),
        ("FFN Gate/Up", 768, 2048),
        ("FFN Down", 2048, 768),
    ]
    layer_res = []
    print("=== [Part 1] Single-Layer B=1 GEMV Microbenchmarks (us, median of 300) ===", flush=True)
    print(f"{'Layer':14s} | {'K -> N':12s} | {'FP16 cuBLAS':>11s} | {'E4 Unfused':>11s} | {'E8 Fused':>10s} | {'E8 vs E4':>8s} | {'MaxErr':>8s}", flush=True)
    print("-" * 90, flush=True)
    for name, K, N in shapes:
        lin = nn.Linear(K, N, bias=False, device=device, dtype=torch.float16)
        e4 = UnfusedInt8Linear(lin).to(device)
        e8 = FusedInt8Linear(lin).to(device)
        x = torch.randn(1, 1, K, device=device, dtype=torch.float16)

        y_e4 = e4(x)
        y_e8 = e8(x)
        max_err = (y_e8 - y_e4).abs().max().item()

        t_fp16 = bench_us(lambda: lin(x))
        t_e4 = bench_us(lambda: e4(x))
        t_e8 = bench_us(lambda: e8(x))
        sp = t_e4 / t_e8
        layer_res.append({
            "layer": name, "K": K, "N": N,
            "fp16_us": round(t_fp16, 2), "e4_unfused_us": round(t_e4, 2), "e8_fused_us": round(t_e8, 2),
            "e8_vs_e4": round(sp, 2), "e8_vs_fp16": round(t_fp16 / t_e8, 2), "max_err_vs_e4": round(max_err, 5),
        })
        print(f"{name:14s} | {K:4d} -> {N:4d} | {t_fp16:9.1f}us | {t_e4:9.1f}us | {t_e8:8.1f}us | {sp:7.2f}x | {max_err:8.2e}", flush=True)

    # 2. End-to-End Mini-Llama3-125M + CUDA Graphs (B=1, T=128, G=64)
    print("\n=== [Part 2] End-to-End Mini-Llama3-125M + CUDA Graphs (B=1, T=128, G=64) ===", flush=True)
    base_model = load_base_125m(device="cuda", dtype=torch.float16)
    prompt = torch.randint(10, 30000, (1, 128), device=device)

    e4_model = quantize_blocks(base_model, UnfusedInt8Linear)
    e8_model = quantize_blocks(base_model, FusedInt8Linear)
    e8_triton_all = copy.deepcopy(e8_model)
    for blk in e8_triton_all.blocks:
        blk.norm1 = TritonRMSNorm(blk.norm1)
        blk.norm2 = TritonRMSNorm(blk.norm2)
        blk.ffn = TritonSwiGLU(blk.ffn)
    e8_triton_all.norm_f = TritonRMSNorm(e8_triton_all.norm_f)

    e2e_res = {}
    for label, m in [
        ("E3_FP16_CUDAGraph", base_model),
        ("E4_Unfused_INT8", e4_model),
        ("E8_Fused_INT8", e8_model),
        ("E8_Fused_INT8_AllTriton", e8_triton_all),
    ]:
        dec = CUDAGraphDecoder(m, batch_size=1, max_seq_len=256, device=device, dtype=torch.float16)
        dec.generate_timed(prompt, max_new_tokens=16)  # warmup
        runs = [dec.generate_timed(prompt, max_new_tokens=64)[1] for _ in range(5)]
        med = {k: round(float(np.median([r[k] for r in runs])), 2) for k in runs[0]}
        e2e_res[label] = med
        print(
            f"  {label:24s} | Decode={med['decode_tok_s']:6.1f} tok/s | TTFT={med['ttft_ms']:5.2f}ms | "
            f"ITL={med['itl_p50_ms']:4.2f}/{med['itl_p95_ms']:4.2f}ms | VRAM={med['peak_vram_mb']:5.1f}MB",
            flush=True,
        )
        del dec
        torch.cuda.empty_cache()

    out_path = ROOT / "results_e8_fused_int8_gemv.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"layer_microbench": layer_res, "e2e_b1_t128": e2e_res}, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
