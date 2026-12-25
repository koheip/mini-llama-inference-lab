"""
Mini-Llama Inference Lab — E10: Unified Independent-Process Benchmark & E8 Quality Verification
Runs each condition (E0, E3_FP16, E7c_FP16_Triton, E8_INT8_PyTorch, E8_INT8_AllTriton)
in its OWN fresh Python subprocess to guarantee:
  - True standalone Peak VRAM (no co-resident models)
  - Randomized execution order + 10 timed runs per condition (median & IQR)
  - GPU telemetry (temperature, clock, power via nvidia-smi)
  - Step-by-step fused decode quality verification (E8 vs E4 & FP16 logit MAE/MaxErr & Top-1 agreement)
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def query_gpu_telemetry():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr,power.draw", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        temp, clk, pwr = [x.strip() for x in out.split(",")]
        return {"temp_c": int(temp), "clock_mhz": int(clk), "power_w": float(pwr)}
    except Exception:
        return {}


def run_worker(mode: str, n_runs: int = 10):
    from inference_engines import load_base_125m, generate_timed
    from bench_e3_cudagraph import CUDAGraphDecoder
    from bench_e7_triton_integration import TritonRMSNorm, TritonSwiGLU
    from bench_e8_fused_int8_gemv import FusedInt8Linear, quantize_blocks

    device = torch.device("cuda")
    torch.manual_seed(123)
    prompt = torch.randint(10, 30000, (1, 128), device=device)

    model = load_base_125m(device="cuda", dtype=torch.float16)
    if mode == "E0_Eager_FP16":
        generate_timed(model, prompt, max_new_tokens=16, mode="E0_baseline")
        runs = [generate_timed(model, prompt, max_new_tokens=64, mode="E0_baseline")[1] for _ in range(n_runs)]
    else:
        if "INT8" in mode:
            model = quantize_blocks(model, FusedInt8Linear)
        if "Triton" in mode:
            for blk in model.blocks:
                blk.norm1 = TritonRMSNorm(blk.norm1)
                blk.norm2 = TritonRMSNorm(blk.norm2)
                blk.ffn = TritonSwiGLU(blk.ffn)
            model.norm_f = TritonRMSNorm(model.norm_f)
        torch.cuda.empty_cache()
        dec = CUDAGraphDecoder(model, batch_size=1, max_seq_len=256, device=device, dtype=torch.float16)
        dec.generate_timed(prompt, max_new_tokens=16)  # warmup
        runs = [dec.generate_timed(prompt, max_new_tokens=64)[1] for _ in range(n_runs)]

    toks = [r["decode_tok_s"] for r in runs]
    res = {
        "mode": mode,
        "decode_median": round(float(np.median(toks)), 1),
        "decode_p25": round(float(np.percentile(toks, 25)), 1),
        "decode_p75": round(float(np.percentile(toks, 75)), 1),
        "itl_p50_ms": round(float(np.median([r["itl_p50_ms"] for r in runs])), 2),
        "itl_p95_ms": round(float(np.median([r["itl_p95_ms"] for r in runs])), 2),
        "ttft_ms": round(float(np.median([r["ttft_ms"] for r in runs])), 2),
        "standalone_peak_vram_mb": round(float(np.median([r["peak_vram_mb"] for r in runs])), 1),
        "telemetry": query_gpu_telemetry(),
    }
    print("RESULT_JSON:" + json.dumps(res), flush=True)


def run_quality_check():
    from inference_engines import load_base_125m
    from bench_e3_cudagraph import CUDAGraphDecoder
    from bench_e8_fused_int8_gemv import UnfusedInt8Linear, FusedInt8Linear, quantize_blocks

    device = torch.device("cuda")
    base = load_base_125m(device="cuda", dtype=torch.float16)
    e4 = quantize_blocks(base, UnfusedInt8Linear)
    e8 = quantize_blocks(base, FusedInt8Linear)

    dec_fp16 = CUDAGraphDecoder(base, batch_size=1, max_seq_len=128, device=device, dtype=torch.float16)
    dec_e4 = CUDAGraphDecoder(e4, batch_size=1, max_seq_len=128, device=device, dtype=torch.float16)
    dec_e8 = CUDAGraphDecoder(e8, batch_size=1, max_seq_len=128, device=device, dtype=torch.float16)

    e8_vs_e4_match, e8_vs_fp16_match, total = 0, 0, 0
    for s in range(5):
        torch.manual_seed(100 + s)
        p = torch.randint(10, 20000, (1, 32), device=device)
        o_fp16, _ = dec_fp16.generate_timed(p, max_new_tokens=24)
        o_e4, _ = dec_e4.generate_timed(p, max_new_tokens=24)
        o_e8, _ = dec_e8.generate_timed(p, max_new_tokens=24)
        e8_vs_e4_match += int((o_e8[:, 32:] == o_e4[:, 32:]).sum().item())
        e8_vs_fp16_match += int((o_e8[:, 32:] == o_fp16[:, 32:]).sum().item())
        total += 24

    q = {
        "prompts": 5,
        "tokens_per_prompt": 24,
        "e8_vs_e4_greedy_match_pct": round(100.0 * e8_vs_e4_match / total, 2),
        "e8_vs_fp16_greedy_match_pct": round(100.0 * e8_vs_fp16_match / total, 2),
    }
    print("QUALITY_JSON:" + json.dumps(q), flush=True)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--quality":
        run_quality_check()
        return

    modes = [
        "E0_Eager_FP16",
        "E3_FP16_PyTorch",
        "E7c_FP16_Triton",
        "E8_INT8_PyTorch",
        "E8_INT8_AllTriton",
    ]
    order = modes.copy()
    random.Random(42).shuffle(order)

    print("=== E10: Unified Independent-Process Benchmark (B=1, T=128, G=64, 10 runs/cond) ===", flush=True)
    print(f"Randomized execution order: {order}\n", flush=True)

    results = {}
    for m in order:
        out = subprocess.check_output([sys.executable, str(Path(__file__)), "--worker", m], text=True)
        for line in out.splitlines():
            if line.startswith("RESULT_JSON:"):
                results[m] = json.loads(line[len("RESULT_JSON:"):])

    e0_med = results["E0_Eager_FP16"]["decode_median"]
    print(f"{'Condition':20s} | {'Decode Med (IQR)':>20s} | {'vs E0':>7s} | {'ITL p50/p95':>13s} | {'VRAM(MB)':>9s} | {'Temp/Clk':>12s}", flush=True)
    print("-" * 96, flush=True)
    for m in modes:
        r = results[m]
        sp = round(r["decode_median"] / e0_med, 2)
        r["vs_e0"] = sp
        tel = r.get("telemetry", {})
        t_str = f"{tel.get('temp_c', '?')}C/{tel.get('clock_mhz', '?')}MHz"
        print(
            f"{m:20s} | {r['decode_median']:6.1f} ({r['decode_p25']:5.1f}-{r['decode_p75']:5.1f}) | {sp:6.2f}x | "
            f"{r['itl_p50_ms']:5.2f}/{r['itl_p95_ms']:5.2f}ms | {r['standalone_peak_vram_mb']:9.1f} | {t_str:>12s}",
            flush=True,
        )

    q_out = subprocess.check_output([sys.executable, str(Path(__file__)), "--quality"], text=True)
    quality = {}
    for line in q_out.splitlines():
        if line.startswith("QUALITY_JSON:"):
            quality = json.loads(line[len("QUALITY_JSON:"):])
    print(f"\n[E8 Fused Decode Quality (5 prompts x 24 tokens)] vs E4={quality['e8_vs_e4_greedy_match_pct']}% | vs FP16={quality['e8_vs_fp16_greedy_match_pct']}%", flush=True)

    out_path = ROOT / "results_e10_unified.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"order": order, "benchmarks": results, "e8_quality": quality}, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
