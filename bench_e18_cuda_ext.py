"""
Mini-Llama Inference Lab — E18: Native CUDA C++ Extension vs. Triton on the SAME OS (WSL2 Linux)
Compares inside Mini-Llama3-125M + CUDA Graphs (B=1, T=128, G=64, 10 runs/cond):
  - E3_FP16_PyTorch  : FP16 + PyTorch RMSNorm + PyTorch SwiGLU
  - E8_Triton_INT8   : Triton INT8 GEMV + Triton RMSNorm + Triton SwiGLU
  - E18a_CUDA_RMS    : Triton INT8 GEMV + CUDA C++ RMSNorm + Triton SwiGLU
  - E18b_CUDA_GEMV   : CUDA C++ INT8 GEMV + Triton RMSNorm + Triton SwiGLU
  - E18c_CUDA_Both   : CUDA C++ INT8 GEMV + CUDA C++ RMSNorm + Triton SwiGLU
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
WSL_MINI = Path("/mnt/c/Users/kohei/.gemini/antigravity/scratch/mini-llm")
if WSL_MINI.exists():
    sys.path.insert(0, str(WSL_MINI))

import inference_engines
CKPT = WSL_MINI / "mini_llama3_ja_125m_base_fp16.pt" if WSL_MINI.exists() else inference_engines.DEFAULT_CKPT

from inference_engines import load_base_125m
from bench_e3_cudagraph import CUDAGraphDecoder
from bench_e7_triton_integration import TritonRMSNorm, TritonSwiGLU
from bench_e8_fused_int8_gemv import FusedInt8Linear, quantize_blocks

import mini_llama_cuda_ext as cuda_ext


class CudaRMSNorm(nn.Module):
    def __init__(self, orig_norm: nn.Module):
        super().__init__()
        self.weight = orig_norm.weight
        self.eps = getattr(orig_norm, "eps", 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cuda_ext.rmsnorm_cuda(x, self.weight, self.eps)


class CudaInt8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-6) / 127.0
        qw = torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8)
        self.register_buffer("qweight", qw.contiguous())
        self.register_buffer("scale", scale.to(torch.float16).contiguous())
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == x.shape[-1]:
            out = cuda_ext.int8_gemv_cuda(x, self.qweight, self.scale)
            return out + self.bias if self.bias is not None else out
        w = self.qweight.to(x.dtype) * self.scale[:, None].to(x.dtype)
        return F.linear(x, w, self.bias)


def build_variant(base_model, gemv_mode: str, rms_mode: str):
    if gemv_mode == "fp16":
        m = copy.deepcopy(base_model)
    elif gemv_mode == "triton":
        m = quantize_blocks(base_model, FusedInt8Linear)
    elif gemv_mode == "cuda":
        m = quantize_blocks(base_model, CudaInt8Linear)
    else:
        raise ValueError(gemv_mode)

    if rms_mode == "triton":
        for blk in m.blocks:
            blk.norm1 = TritonRMSNorm(blk.norm1)
            blk.norm2 = TritonRMSNorm(blk.norm2)
            blk.ffn = TritonSwiGLU(blk.ffn)
        m.norm_f = TritonRMSNorm(m.norm_f)
    elif rms_mode == "cuda":
        for blk in m.blocks:
            blk.norm1 = CudaRMSNorm(blk.norm1)
            blk.norm2 = CudaRMSNorm(blk.norm2)
            blk.ffn = TritonSwiGLU(blk.ffn)
        m.norm_f = CudaRMSNorm(m.norm_f)
    return m


def main():
    device = torch.device("cuda")
    torch.manual_seed(123)
    prompt = torch.randint(10, 30000, (1, 128), device=device)
    base_model = load_base_125m(ckpt_path=CKPT, device="cuda", dtype=torch.float16)

    variants = [
        ("E3_FP16_PyTorch", "fp16", "pytorch"),
        ("E8_Triton_INT8", "triton", "triton"),
        ("E18a_CUDA_RMS", "triton", "cuda"),
        ("E18b_CUDA_GEMV", "cuda", "triton"),
        ("E18c_CUDA_Both", "cuda", "cuda"),
    ]

    # 1. Parity Check (E18c vs E8_Triton_INT8)
    m_e8 = build_variant(base_model, "triton", "triton")
    m_18c = build_variant(base_model, "cuda", "cuda")
    d_e8 = CUDAGraphDecoder(m_e8, batch_size=1, max_seq_len=128, device=device, dtype=torch.float16)
    d_18c = CUDAGraphDecoder(m_18c, batch_size=1, max_seq_len=128, device=device, dtype=torch.float16)
    p_test = torch.randint(10, 1000, (1, 32), device=device)
    o_e8, _ = d_e8.generate_timed(p_test, max_new_tokens=24)
    o_18c, _ = d_18c.generate_timed(p_test, max_new_tokens=24)
    parity = bool(torch.equal(o_e8, o_18c))
    print(f"[CUDA Graph Parity (24 greedy tokens)] E18c_CUDA_Both == E8_Triton_INT8: {parity}", flush=True)
    del d_e8, d_18c, m_e8, m_18c
    torch.cuda.empty_cache()

    # 2. Same-OS WSL2 Benchmark (10 runs/cond)
    print(f"\n=== E18: Same-OS (WSL2 Linux) Triton vs. Native CUDA C++ Extension (B=1, T=128, G=64) ===", flush=True)
    print(f"{'Variant':18s} | {'Decode Med (IQR)':>20s} | {'vs E8':>7s} | {'ITL p50/p95':>13s} | {'TTFT(ms)':>8s}", flush=True)
    print("-" * 78, flush=True)

    results = {"parity_e18c_vs_e8": parity, "benchmarks": {}}
    e8_med = None
    for name, g_m, r_m in variants:
        m = build_variant(base_model, g_m, r_m)
        dec = CUDAGraphDecoder(m, batch_size=1, max_seq_len=256, device=device, dtype=torch.float16)
        dec.generate_timed(prompt, max_new_tokens=16)  # warmup
        runs = [dec.generate_timed(prompt, max_new_tokens=64)[1] for _ in range(10)]
        toks = [r["decode_tok_s"] for r in runs]
        med = round(float(np.median(toks)), 1)
        if name == "E8_Triton_INT8":
            e8_med = med
        res = {
            "decode_median": med,
            "decode_p25": round(float(np.percentile(toks, 25)), 1),
            "decode_p75": round(float(np.percentile(toks, 75)), 1),
            "itl_p50_ms": round(float(np.median([r["itl_p50_ms"] for r in runs])), 2),
            "itl_p95_ms": round(float(np.median([r["itl_p95_ms"] for r in runs])), 2),
            "ttft_ms": round(float(np.median([r["ttft_ms"] for r in runs])), 2),
        }
        results["benchmarks"][name] = res
        vs_e8 = f"{med / e8_med:.3f}x" if e8_med else "  —   "
        print(
            f"{name:18s} | {med:6.1f} ({res['decode_p25']:5.1f}-{res['decode_p75']:5.1f}) | {vs_e8:>7s} | "
            f"{res['itl_p50_ms']:5.2f}/{res['itl_p95_ms']:5.2f}ms | {res['ttft_ms']:8.2f}",
            flush=True,
        )
        del dec, m
        torch.cuda.empty_cache()

    out_path = ROOT / "results_e18_cuda_ext.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
