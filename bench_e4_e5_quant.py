"""
Mini-Llama Inference Lab — E4 (INT8 Weight-Only) & E5 (INT4 Packed Weight-Only) Quantization Benchmark.
Directly tests the core ML Systems question:
  "For a 125M LLM on RTX 4070 Ti, do INT8/INT4 weight-only quantization actually speed up inference,
   or does dequantization overhead outweigh memory-bandwidth savings?"
Measures: Weight Size (MB), Peak VRAM (MB), CUDA-Graph Decode tok/s & ITL p50, and Held-Out FineWeb-2 Val PPL.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from inference_engines import load_base_125m, MINI_LLM_DIR
from bench_e3_cudagraph import CUDAGraphDecoder

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
TOK_PATH = MINI_LLM_DIR / "runs_125m_logs" / "tokenizer_ja_32k.json"
VAL_FW2 = MINI_LLM_DIR / "sft_retention_study" / "data_cache" / "val_fineweb2_ja.jsonl"


class Int8WeightOnlyLinear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only quantization."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w)


class Int4WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT4 weight-only quantization (2x 4-bit weights packed into uint8)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        assert w.size(1) % 2 == 0
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.round(w / scale).clamp(-8, 7).to(torch.int8)
        # Shift [-8, 7] -> [0, 15] and pack two 4-bit values per uint8
        q_u = (q + 8).to(torch.uint8)
        packed = (q_u[:, 0::2] << 4) | (q_u[:, 1::2] & 0x0F)
        self.register_buffer("packed_w", packed)
        self.register_buffer("scale", scale.to(torch.float16))
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hi = ((self.packed_w >> 4) & 0x0F).to(torch.int8) - 8
        lo = (self.packed_w & 0x0F).to(torch.int8) - 8
        q = torch.stack([hi, lo], dim=-1).reshape(self.out_features, self.in_features)
        w = q.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w)


def quantize_transformer_linears(model, mode: str):
    cls = Int8WeightOnlyLinear if mode == "int8" else Int4WeightOnlyLinear
    for blk in model.blocks:
        for sub in (blk.attn, blk.ffn):
            for name, mod in list(sub.named_children()):
                if isinstance(mod, nn.Linear):
                    setattr(sub, name, cls(mod))
    return model


def model_size_mb(model) -> float:
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    n_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return round(n_bytes / (1024 ** 2), 1)


@torch.no_grad()
def eval_fw2_ppl(model, tok, device, max_docs=30):
    model.eval()
    total_loss, total_toks = 0.0, 0
    with VAL_FW2.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                break
            text = json.loads(line)["text"]
            ids = tok.encode(text).ids[:512]
            if len(ids) < 8:
                continue
            xb = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            yb = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits, loss = model(xb, yb)
            total_loss += float(loss.item()) * (len(ids) - 1)
            total_toks += len(ids) - 1
    return round(math.exp(total_loss / max(total_toks, 1)), 2)


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    torch.manual_seed(123)
    prompt_b1 = torch.randint(10, 30000, (1, 128), device=device)
    prompt_b8 = torch.randint(10, 30000, (8, 128), device=device)

    results = {}
    print(f"{'Mode':18s} | {'Size(MB)':>8s} | {'VRAM(MB)':>8s} | {'B1 tok/s':>9s} | {'B1 ITL':>8s} | {'B8 tok/s':>9s} | {'FW2 PPL':>7s}", flush=True)
    print("-" * 82, flush=True)

    for label, qmode in [("E3_FP16_Graph", None), ("E4_INT8_Graph", "int8"), ("E5_INT4_Graph", "int4")]:
        model = load_base_125m(device="cuda", dtype=torch.float16)
        if qmode is not None:
            model = quantize_transformer_linears(model, qmode).to(device).eval()
        sz = model_size_mb(model)
        ppl = eval_fw2_ppl(model, tok, device, max_docs=30)

        dec1 = CUDAGraphDecoder(model, batch_size=1, max_seq_len=256, device=device, dtype=torch.float16)
        dec1.generate_timed(prompt_b1, max_new_tokens=16)
        r1 = [dec1.generate_timed(prompt_b1, max_new_tokens=64)[1] for _ in range(3)]
        b1_tps = round(float(np.median([x["decode_tok_s"] for x in r1])), 1)
        b1_itl = round(float(np.median([x["itl_p50_ms"] for x in r1])), 2)
        vram = round(float(np.median([x["peak_vram_mb"] for x in r1])), 1)

        dec8 = CUDAGraphDecoder(model, batch_size=8, max_seq_len=256, device=device, dtype=torch.float16)
        dec8.generate_timed(prompt_b8, max_new_tokens=16)
        r8 = [dec8.generate_timed(prompt_b8, max_new_tokens=64)[1] for _ in range(3)]
        b8_tps = round(float(np.median([x["decode_tok_s"] for x in r8])), 1)

        results[label] = {
            "weight_size_mb": sz,
            "peak_vram_b1_mb": vram,
            "b1_decode_tok_s": b1_tps,
            "b1_itl_p50_ms": b1_itl,
            "b8_decode_tok_s": b8_tps,
            "fw2_val_ppl": ppl,
        }
        print(f"{label:18s} | {sz:8.1f} | {vram:8.1f} | {b1_tps:9.1f} | {b1_itl:7.2f}ms | {b8_tps:9.1f} | {ppl:7.2f}", flush=True)
        del model, dec1, dec8
        torch.cuda.empty_cache()

    out_json = ROOT / "results_e4_e5_quant.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_json}", flush=True)

    # Full E0 -> E5 summary figure
    labels = ["E0\nBaseline\nFP16", "E1\nStatic KV\nFP16", "E3\nCUDA Graph\nFP16", "E4\nCUDA Graph\nINT8", "E5\nCUDA Graph\nINT4"]
    b1_vals = [72.4, 76.3, results["E3_FP16_Graph"]["b1_decode_tok_s"], results["E4_INT8_Graph"]["b1_decode_tok_s"], results["E5_INT4_Graph"]["b1_decode_tok_s"]]
    sz_vals = [238.9, 238.9, results["E3_FP16_Graph"]["weight_size_mb"], results["E4_INT8_Graph"]["weight_size_mb"], results["E5_INT4_Graph"]["weight_size_mb"]]
    cols = ["#94a3b8", "#38bdf8", "#16a34a", "#f59e0b", "#ef4444"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    bars0 = axes[0].bar(range(len(labels)), b1_vals, color=cols, width=0.55)
    axes[0].set_title("B=1 Decode Speed (tok/s, higher = better)")
    axes[0].set_xticks(range(len(labels))); axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Tokens / sec"); axes[0].grid(axis="y", alpha=0.25)
    for b, v in zip(bars0, b1_vals):
        axes[0].text(b.get_x() + b.get_width()/2, v + 12, f"{v:.0f}", ha="center", fontsize=9, fontweight="bold")

    bars1 = axes[1].bar(range(len(labels)), sz_vals, color=cols, width=0.55)
    axes[1].set_title("Model Weight Footprint (MB, lower = better)")
    axes[1].set_xticks(range(len(labels))); axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Weight Size (MB)"); axes[1].grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, sz_vals):
        axes[1].text(b.get_x() + b.get_width()/2, v + 6, f"{v:.0f}MB", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e0_to_e5_summary.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_e0_to_e5_summary.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig_e0_to_e5_summary.png'}", flush=True)


if __name__ == "__main__":
    main()
