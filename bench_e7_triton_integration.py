"""
Mini-Llama Inference Lab — E7: End-to-End Integration of Custom Triton Kernels
(Fused RMSNorm & Fused SwiGLU) into Mini-Llama3-125M + CUDA Graphs!

Ablation configs (all with Static KV Cache + CUDA Graphs, FP16):
  - E3  : PyTorch RMSNorm + PyTorch SwiGLU (baseline)
  - E7a : Triton RMSNorm  + PyTorch SwiGLU
  - E7b : PyTorch RMSNorm + Triton SwiGLU
  - E7c : Triton RMSNorm  + Triton SwiGLU
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from inference_engines import load_base_125m
from bench_e3_cudagraph import CUDAGraphDecoder
from triton_kernels import triton_rmsnorm, triton_swiglu

ROOT = Path(__file__).resolve().parent


class TritonRMSNorm(nn.Module):
    def __init__(self, orig_norm: nn.Module):
        super().__init__()
        self.weight = orig_norm.weight
        self.eps = getattr(orig_norm, "eps", 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_rmsnorm(x, self.weight, self.eps)


class TritonSwiGLU(nn.Module):
    def __init__(self, orig_ffn: nn.Module):
        super().__init__()
        self.w1 = orig_ffn.w_gate
        self.w3 = orig_ffn.w_up
        self.w2 = orig_ffn.w_down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(triton_swiglu(self.w1(x), self.w3(x)))


def patch_model(base_model, use_triton_rms: bool, use_triton_swiglu: bool):
    m = copy.deepcopy(base_model)
    if use_triton_rms:
        for blk in m.blocks:
            blk.norm1 = TritonRMSNorm(blk.norm1)
            blk.norm2 = TritonRMSNorm(blk.norm2)
        m.norm_f = TritonRMSNorm(m.norm_f)
    if use_triton_swiglu:
        for blk in m.blocks:
            blk.ffn = TritonSwiGLU(blk.ffn)
    return m


def main():
    device = torch.device("cuda")
    base_model = load_base_125m(device="cuda", dtype=torch.float16)

    variants = [
        ("E3_PyTorch", False, False),
        ("E7a_TritonRMS", True, False),
        ("E7b_TritonSwiGLU", False, True),
        ("E7c_TritonBoth", True, True),
    ]
    configs = [(1, 128, 64), (8, 128, 64), (8, 512, 64)]

    # 1. Greedy Parity Check against E3
    torch.manual_seed(42)
    p_test = torch.randint(10, 1000, (2, 32), device=device)
    dec_ref = CUDAGraphDecoder(base_model, batch_size=2, max_seq_len=128, device=device, dtype=torch.float16)
    out_ref, _ = dec_ref.generate_timed(p_test, max_new_tokens=24)

    results = {"parity": {}, "benchmarks": []}
    for name, u_rms, u_swi in variants[1:]:
        m = patch_model(base_model, u_rms, u_swi)
        dec = CUDAGraphDecoder(m, batch_size=2, max_seq_len=128, device=device, dtype=torch.float16)
        out_v, _ = dec.generate_timed(p_test, max_new_tokens=24)
        match_pct = round(100.0 * float((out_v == out_ref).float().mean().item()), 2)
        results["parity"][name] = {"exact_equal": bool(torch.equal(out_v, out_ref)), "token_match_pct": match_pct}
        print(f"[Parity 24 greedy tokens] {name:18s} vs E3: exact={torch.equal(out_v, out_ref)} ({match_pct}%)", flush=True)
        del dec, m
        torch.cuda.empty_cache()

    # 2. End-to-End CUDA Graphs Benchmarks
    print(f"\n{'Config':12s} | {'Variant':18s} | {'Decode tok/s':>12s} | {'vs E3':>7s} | {'TTFT(ms)':>8s} | {'ITL p50/p95(ms)':>16s}", flush=True)
    print("-" * 86, flush=True)

    for B, T, G in configs:
        torch.manual_seed(123)
        prompt = torch.randint(10, 30000, (B, T), device=device)
        row = {"batch": B, "prompt_len": T, "gen_len": G, "variants": {}}
        e3_tok_s = None
        for name, u_rms, u_swi in variants:
            m = patch_model(base_model, u_rms, u_swi)
            dec = CUDAGraphDecoder(m, batch_size=B, max_seq_len=T + G, device=device, dtype=torch.float16)
            dec.generate_timed(prompt, max_new_tokens=16)  # warmup
            runs = [dec.generate_timed(prompt, max_new_tokens=G)[1] for _ in range(5)]
            med = {k: round(float(np.median([r[k] for r in runs])), 2) for k in runs[0]}
            if e3_tok_s is None:
                e3_tok_s = med["decode_tok_s"]
            ratio = round(med["decode_tok_s"] / e3_tok_s, 3)
            med["vs_e3"] = ratio
            row["variants"][name] = med
            print(
                f"B={B:<2d} T={T:<3d}   | {name:18s} | {med['decode_tok_s']:12.1f} | {ratio:6.3f}x | "
                f"{med['ttft_ms']:8.2f} | {med['itl_p50_ms']:6.2f} / {med['itl_p95_ms']:6.2f}",
                flush=True,
            )
            del dec, m
            torch.cuda.empty_cache()
        results["benchmarks"].append(row)

    out_path = ROOT / "results_e7_triton_integration.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
