# Mini-Llama Inference Lab

**Efficient Japanese LLM Inference on Consumer GPUs (RTX 4070 Ti, 12 GB)** — systematic profiling and optimization of our self-pretrained **Mini-Llama3-125M** (16 layers, `d=768`, 12Q/4KV GQA, RoPE, SwiGLU, 32k BPE, 2.50B Japanese FineWeb-2 tokens).

![E0 to E5 Summary](figures/fig_e0_to_e5_summary.png)

---

## Key Results (`E0 → E5`, RTX 4070 Ti, Windows PyTorch 2.11+cu128)

All non-quantized optimizations (`E1`, `E2`, `E3`) are verified for **100% token-for-token greedy generation parity** against `E0`.

| Config | Description | Weight Size | Peak VRAM (B=1) | B=1 Decode ↑ | B=8 Decode ↑ | FW2 Val PPL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | Baseline (`torch.cat` KV Cache, FP16) | 239.0 MB | 263.8 MB | 72.4 tok/s | 559.9 tok/s | 33.01 |
| **`E1`** | Pre-allocated Static KV Cache (FP16) | 239.0 MB | 263.8 MB | 76.3 tok/s | 569.6 tok/s | 33.01 |
| **`E2`** | Static KV + `enable_gqa=True` SDPA (FP16) | 239.0 MB | 263.8 MB | 60.7 tok/s | 460.1 tok/s | 33.01 |
| **`E3`** | **Static KV + CUDA Graphs (FP16)** | 239.0 MB | 281.8 MB | **482.7–507.2 tok/s (`7.01×`)** | **3,184–3,295 tok/s (`5.88×`)** | **33.01** |
| **`E4`** | CUDA Graphs + INT8 Weight-Only | **143.3 MB** (-40%) | **200.4 MB** | 332.2 tok/s (`4.6×`) | 2,377.1 tok/s | **33.03** (+0.02) |
| **`E5`** | CUDA Graphs + INT4 Packed Weight-Only | **95.3 MB** (-60%) | **167.5 MB** | 217.2 tok/s (`3.0×`) | 1,618.3 tok/s | 35.75 (+2.74) |

---

## Core ML Systems Findings
1. **125M Decode is 96% CPU Kernel-Launch Bound**: At FP16 (`250 MB` weights) on RTX 4070 Ti (`504 GB/s` bandwidth), theoretical weight-read time is `~0.5 ms`, yet `E0` took `13.3 ms/step` for *both* `B=1` and `B=8` — proving Python dispatch overhead dominated.
2. **CUDA Graphs (`E3`) Deliver `7.01×` Speedup with Zero Accuracy Loss**: Capturing our `E1` Static KV Cache decode loop into a single `torch.cuda.CUDAGraph` replay cut `B=1` ITL from `13.27 ms → 1.88 ms` (`507.2 tok/s`) and pushed `B=8` throughput to **`3,295.0 tok/s`**.
3. **Why `enable_gqa=True` (`E2`) Was Slower**: On Windows PyTorch 2.11, `enable_gqa=True` triggered a fallback from Flash/MemEfficient SDPA to the slower Math backend (`TTFT 27.8 → 79.8 ms` at `B=8, T=512`).
4. **Does INT8/INT4 Quantization Speed Up a 125M LLM?**: Without fused quantized GEMM kernels, pure-PyTorch dequantization overhead outweighs memory-bandwidth savings (`FP16 483 tok/s > INT8 332 tok/s > INT4 217 tok/s`), while **INT8 cuts weight footprint by 40% (`143 MB`) with only `+0.02` PPL change**.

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
