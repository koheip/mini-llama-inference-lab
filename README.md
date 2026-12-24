# Mini-Llama Inference Lab

**Efficient Japanese LLM Inference on Consumer GPUs (RTX 4070 Ti, 12 GB)** — systematic profiling and optimization of our self-pretrained **Mini-Llama3-125M** (16 layers, `d=768`, 12Q/4KV GQA, RoPE, SwiGLU, 32k BPE, 2.50B Japanese FineWeb-2 tokens).

![E0 to E5 Summary](figures/fig_e0_to_e5_summary.png)

---

## Key Results (`E0 → E5`, RTX 4070 Ti, Windows PyTorch 2.11+cu128)

All non-quantized optimizations (`E1`, `E2`, `E3`) are verified for **100% token-for-token greedy generation parity** against `E0` (tested over 24-token greedy generation). Decode speed, ITL, and Peak VRAM below are measured at `prompt_len=128, gen_len=64` (`results_e0_e1_e2.json`, `results_e3_cudagraph.json`, `results_e4_e5_quant.json`).

| Config | Description | Weight Size | Peak VRAM (B=1, T=128) | B=1 Decode ↑ | B=1 ITL p50 / p95 ↓ | B=8 Decode ↑ | FW2 Val PPL (30 docs) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | Baseline (`torch.cat` KV Cache, FP16) | 239.0 MB | 284.8 MB | 72.4 tok/s | 13.27 / 16.57 ms | 559.9 tok/s | 33.01 |
| **`E1`** | Pre-allocated Static KV Cache (FP16) | 239.0 MB | 263.8 MB\* | 76.3 tok/s | 12.83 / 15.92 ms | 569.6 tok/s | 33.01 |
| **`E2`** | Static KV + `enable_gqa=True` SDPA (FP16) | 239.0 MB | 263.8 MB\* | 60.7 tok/s | 16.21 / 19.84 ms | 460.1 tok/s | 33.01 |
| **`E3`** | **Static KV + CUDA Graphs (FP16)** | 239.0 MB | 293.8 MB | **507.2 tok/s (`7.01×`)** | **1.88 / 2.38 ms** | **3,295.0 tok/s (`5.88×`)** | **33.01** |
| **`E4`** | CUDA Graphs + INT8 Weight-Only | **143.3 MB** (-40%) | **200.4 MB** | 332.2 tok/s (`4.59×`) | — | 2,377.1 tok/s | **33.03** (+0.06%) |
| **`E5`** | CUDA Graphs + INT4 Packed Weight-Only | **95.3 MB** (-60%) | **167.5 MB** | 217.2 tok/s (`3.00×`) | — | 1,618.3 tok/s | 35.75 (+8.30%) |

*\*`E1`/`E2` Peak VRAM is from `results_e0_e1_e2.json` (`B=1, prompt=128`); `E0`/`E3` Peak VRAM and ITL are from the paired `results_e3_cudagraph.json` run (`B=1, prompt=128, gen=64`). FW2 Val PPL is evaluated on 30 Japanese FineWeb-2 validation documents as a quick quantization sanity check rather than a full downstream benchmark.*

---

## Core ML Systems Findings
1. **CUDA Graphs Substantially Reduce Eager Decode Overhead (`7.01×`)**: At batch size 1 (`prompt=128, gen=64`), capturing our `E1` Static KV Cache decode step into a `torch.cuda.CUDAGraph` replay increased decode throughput from `72.4` to **`507.2 tok/s` (`7.01×`)**, cut `ITL p50` from `13.27 → 1.88 ms` and **`ITL p95` from `16.57 → 2.38 ms`**, and pushed `B=8` throughput to **`3,295.0 tok/s` (`5.88×`)** — suggesting substantial host-side dispatch and kernel-launch overhead in eager execution.
2. **Why `enable_gqa=True` (`E2`) Was Slower**: On Windows PyTorch 2.11, `enable_gqa=True` triggered a fallback from Flash/MemEfficient SDPA to the slower Math backend (`TTFT 27.8 → 79.8 ms` at `B=8, T=512`).
3. **Does INT8/INT4 Quantization Speed Up a 125M LLM?**: Without fused quantized GEMM kernels, pure-PyTorch dequantization overhead outweighs memory-bandwidth savings (`FP16 507.2 tok/s > INT8 332.2 tok/s > INT4 217.2 tok/s`), while **INT8 cuts weight footprint by 40% (`143.3 MB`) with only `+0.06%` PPL change** on the 30-document validation check.

---

## Quick Reproduction
```bash
python bench_e0_e1_e2.py      # E0, E1, E2 parity + RTX 4070 Ti benchmark
python bench_e3_cudagraph.py  # E3 CUDA Graphs parity + 7.01x speedup benchmark
python bench_e4_e5_quant.py   # E4 (INT8) & E5 (INT4) speed/VRAM/PPL benchmark
python profile_e0_vs_e3.py    # PyTorch Profiler CPU vs CUDA breakdown
```

## License
MIT License — see [`LICENSE`](LICENSE).
