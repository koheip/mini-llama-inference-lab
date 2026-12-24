"""
Benchmark E0 (Baseline), E1 (Static KV Cache), and E2 (Static KV + Native GQA SDPA)
on RTX 4070 Ti across prompt lengths {32, 128, 512} and batch sizes {1, 4, 8}.
Verifies 100% greedy token parity before benchmarking and saves JSON + comparison figure.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from inference_engines import load_base_125m, generate_timed

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def verify_parity(model, device):
    torch.manual_seed(42)
    prompt = torch.randint(10, 1000, (2, 32), device=device)
    out_e0, _ = generate_timed(model, prompt, max_new_tokens=24, mode="E0_baseline")
    out_e1, _ = generate_timed(model, prompt, max_new_tokens=24, mode="E1_static_kv")
    out_e2, _ = generate_timed(model, prompt, max_new_tokens=24, mode="E2_static_gqa")
    p01 = torch.equal(out_e0, out_e1)
    p02 = torch.equal(out_e0, out_e2)
    print(f"[Parity Check (FP16, 24 greedy tokens)] E0==E1: {p01} | E0==E2: {p02}", flush=True)
    assert p01 and p02, "Greedy generation parity failed!"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Mini-Llama Inference Lab (E0-E2) on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})...", flush=True)
    model = load_base_125m(device=str(device), dtype=torch.float16)

    verify_parity(model, device)

    modes = ["E0_baseline", "E1_static_kv", "E2_static_gqa"]
    configs = [
        (1, 32, 64),
        (1, 128, 64),
        (1, 512, 64),
        (4, 128, 64),
        (8, 128, 64),
        (8, 512, 64),
    ]

    results = []
    print(f"\n{'Config (B,T,G)':16s} | {'Mode':14s} | {'TTFT(ms)':>8s} | {'Dec tok/s':>9s} | {'ITL p50':>7s} | {'ITL p95':>7s} | {'VRAM(MB)':>8s}", flush=True)
    print("-" * 86, flush=True)

    for B, T, G in configs:
        torch.manual_seed(123)
        prompt = torch.randint(10, 30000, (B, T), device=device)
        row_entry = {"batch": B, "prompt_len": T, "gen_len": G, "modes": {}}
        for m in modes:
            # Warmup
            generate_timed(model, prompt, max_new_tokens=16, mode=m)
            # Timed (3 repeats, take median)
            runs = [generate_timed(model, prompt, max_new_tokens=G, mode=m)[1] for _ in range(3)]
            agg = {
                k: round(float(np.median([r[k] for r in runs])), 2)
                for k in runs[0].keys()
            }
            row_entry["modes"][m] = agg
            print(
                f"B={B:<2d} T={T:<3d} G={G:<2d} | {m:14s} | {agg['ttft_ms']:8.2f} | {agg['decode_tok_s']:9.1f} | {agg['itl_p50_ms']:7.3f} | {agg['itl_p95_ms']:7.3f} | {agg['peak_vram_mb']:8.1f}",
                flush=True,
            )
        results.append(row_entry)

    out_json = ROOT / "results_e0_e1_e2.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_json}", flush=True)

    # Plot Decode Throughput & TTFT comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels = [f"B{r['batch']}\nT{r['prompt_len']}" for r in results]
    x = np.arange(len(labels))
    w = 0.25
    colors = {"E0_baseline": "#94a3b8", "E1_static_kv": "#38bdf8", "E2_static_gqa": "#16a34a"}
    names = {"E0_baseline": "E0: Baseline (torch.cat)", "E1_static_kv": "E1: Static KV Cache", "E2_static_gqa": "E2: Static KV + Native GQA"}

    for i, m in enumerate(modes):
        dec_vals = [r["modes"][m]["decode_tok_s"] for r in results]
        ttft_vals = [r["modes"][m]["ttft_ms"] for r in results]
        axes[0].bar(x + (i - 1) * w, dec_vals, w, color=colors[m], label=names[m])
        axes[1].bar(x + (i - 1) * w, ttft_vals, w, color=colors[m], label=names[m])

    axes[0].set_title("Decode Throughput (tokens/sec, higher = better)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylabel("Tokens / sec"); axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.5)
    axes[1].set_title("Time to First Token — TTFT (ms, lower = better)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels); axes[1].set_ylabel("TTFT (ms)"); axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e0_e1_e2_benchmark.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_e0_e1_e2_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig_e0_e1_e2_benchmark.png'}", flush=True)


if __name__ == "__main__":
    main()
