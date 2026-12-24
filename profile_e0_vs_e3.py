"""
Quick PyTorch Profiler comparison: E0 (Baseline) vs E3 (Static KV + CUDA Graph) on RTX 4070 Ti.
Quantifies CPU dispatch overhead vs actual CUDA kernel execution time.
"""
import torch
from torch.profiler import profile, ProfilerActivity
from inference_engines import load_base_125m, generate_timed
from bench_e3_cudagraph import CUDAGraphDecoder


def main():
    device = torch.device("cuda")
    model = load_base_125m(device="cuda", dtype=torch.float16)
    prompt = torch.randint(10, 30000, (1, 128), device=device)

    # Warmup
    generate_timed(model, prompt, max_new_tokens=8, mode="E0_baseline")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_e0:
        generate_timed(model, prompt, max_new_tokens=16, mode="E0_baseline")
    print("=== E0 Baseline Top 6 CUDA Ops ===")
    print(prof_e0.key_averages().table(sort_by="cuda_time_total", row_limit=6))

    dec = CUDAGraphDecoder(model, batch_size=1, max_seq_len=256, device=device, dtype=torch.float16)
    dec.generate_timed(prompt, max_new_tokens=8)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_e3:
        dec.generate_timed(prompt, max_new_tokens=16)
    print("=== E3 CUDA Graph Top 6 CUDA Ops ===")
    print(prof_e3.key_averages().table(sort_by="cuda_time_total", row_limit=6))


if __name__ == "__main__":
    main()
