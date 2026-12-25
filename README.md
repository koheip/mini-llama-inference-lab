# Mini-Llama Inference Lab

**Efficient Japanese LLM Inference on Consumer GPUs (RTX 4070 Ti, 12 GB)** — systematic profiling and optimization of our self-pretrained **Mini-Llama3-125M** (16 layers, `d=768`, 12Q/4KV GQA, RoPE, SwiGLU, 32k BPE, 2.50B Japanese FineWeb-2 tokens).

![E0 to E5 Summary](figures/fig_e0_to_e5_summary.png)

---

## Key Results (`E0 → E9`, RTX 4070 Ti, Windows PyTorch 2.11+cu128, Triton 3.9.0)

All non-quantized optimizations (`E1`, `E2`, `E3`, `E7`) are verified for **100% token-for-token greedy generation parity** against `E0`/`E3` (tested over 24-token greedy generation). Decode speed and ITL below are measured at `prompt_len=128, gen_len=64`.

| Config | Description | Weight Size | B=1 Decode ↑ | B=1 ITL p50 / p95 ↓ | B=8 Decode ↑ | FW2 Val PPL (30 docs) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | Baseline (`torch.cat` KV Cache, FP16) | 239.0 MB | 72.4 tok/s | 13.27 / 16.57 ms | 559.9 tok/s | 33.01 |
| **`E1`** | Pre-allocated Static KV Cache (FP16) | 239.0 MB | 76.3 tok/s | 12.83 / 15.92 ms | 569.6 tok/s | 33.01 |
| **`E2`** | Static KV + `enable_gqa=True` SDPA (FP16) | 239.0 MB | 60.7 tok/s | 16.21 / 19.84 ms | 460.1 tok/s | 33.01 |
| **`E3`** | Static KV + CUDA Graphs (FP16 cuBLAS) | 239.0 MB | 469.4–507.2 tok/s (`7.01×`) | 1.88 / 2.38 ms | 3,262.6–3,295.0 tok/s | 33.01 |
| **`E4`** | CUDA Graphs + Unfused INT8 Weight-Only | **143.3 MB** (-40%) | 320.1–332.2 tok/s | 2.95 / 3.79 ms | 2,377.1 tok/s | **33.03** (+0.06%) |
| **`E5`** | CUDA Graphs + Unfused INT4 Packed | **95.3 MB** (-60%) | 217.2 tok/s | — | 1,618.3 tok/s | 35.75 (+8.30%) |
| **`E7c`** | **CUDA Graphs + Custom Triton RMSNorm & SwiGLU (FP16)** | 239.0 MB | **641.6 tok/s (`8.86×`)** | **1.45 / 2.33 ms** | **3,955.5 tok/s** (`3,969` E7a) | **33.01** |
| **`E8`** | **CUDA Graphs + Custom Triton Fused INT8 GEMV** | **143.3 MB** (-40%) | **515.9 tok/s** (beats E3 FP16) | 1.78 / 2.69 ms | — | **33.03** |
| **`E8+All`** | **CUDA Graphs + All Custom Triton Kernels (INT8 GEMV + RMSNorm + SwiGLU)** | **143.3 MB** (-40%) | **672.2 tok/s (`9.28×`)** | **1.37 / 2.04 ms** | — | **33.03** |

### Custom Triton GPU Kernel Microbenchmarks (`E6`, `E8`, `E9` on RTX 4070 Ti, GDDR6X Peak DRAM = `504.2 GB/s`, FP16 Tensor Core Peak = `80.1 TFLOPS`)
- **`E6` Fused RMSNorm (`D=768`) & Fused SwiGLU (`D_FF=2048`)**: Up to **`5.14×`** speedup on RMSNorm (`M=8192`, `40.7 us` vs. `208.9 us`, `618.8 GB/s` effective BW with L2 residency) and **`1.54×`** on SwiGLU (`M=8192`, `429.3 GB/s` = `85.1%` of peak DRAM bandwidth).
- **`E8` Fused INT8 Weight-Only GEMV (`y_i = s_i * sum_j x_j Q_ij`)**: **`1.33×–1.44×`** faster than unfused INT8 (`E4`) across all 4 projection shapes (`max_err = 9.77e-04`), eliminating FP16 weight writeback and surpassing FP16 cuBLAS end-to-end (`515.9` vs. `469.4 tok/s`).
- **`E9` Tiled MatMul (`tl.dot` Tensor Core + L2 Swizzling + Autotuning)**: Matches NVIDIA cuBLAS at **`76.6 TFLOPS`** (`101.8%` of cuBLAS at `2048×2048`) and **`78.7 TFLOPS`** (`100.1%` of cuBLAS, `max_err = 0.00e+00` at `4096×4096`).

---

## Quick Reproduction
```bash
python bench_e0_e1_e2.py           # E0, E1, E2 parity + RTX 4070 Ti benchmark
python bench_e3_cudagraph.py       # E3 CUDA Graphs parity + 7.01x speedup
python bench_e4_e5_quant.py        # E4 (INT8) & E5 (INT4) speed/VRAM/PPL
python bench_e6_triton_kernels.py  # E6 Custom Triton RMSNorm & SwiGLU DRAM BW
python bench_e7_triton_integration.py # E7 End-to-end Triton + CUDA Graphs (641.6 tok/s)
python bench_e8_fused_int8_gemv.py # E8 Custom Triton Fused INT8 GEMV (672.2 tok/s)
python bench_e9_tiled_matmul.py    # E9 Custom Triton Tiled MatMul (78.7 TFLOPS)
```

## License
MIT License — see [`LICENSE`](LICENSE).
