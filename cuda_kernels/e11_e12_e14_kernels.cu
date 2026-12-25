/*
 * Mini-Llama CUDA Kernel Lab — E11, E12, E14 in Native CUDA C++ (RTX 4070 Ti, sm_89)
 *
 * Implements & benchmarks 3 hand-written CUDA C++ kernels with zero framework overhead:
 *   - E11: Coalesced FP16 Vector Add
 *   - E12: Fused FP16 RMSNorm using Warp Shuffle (__shfl_down_sync) + Shared Memory Reduction (D=768)
 *   - E14: Fused INT8 Weight-Only GEMV (y_i = s_i * sum_j x_j * Q_ij) using Warp Reduction
 *
 * Compile (WSL2 Ubuntu):
 *   nvcc -O3 -arch=sm_89 e11_e12_e14_kernels.cu -o e11_e12_e14_kernels
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// ---------------- E11: Coalesced FP16 Vector Add ----------------
__global__ void vector_add_fp16_kernel(const half* __restrict__ a,
                                       const half* __restrict__ b,
                                       half* __restrict__ c,
                                       int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = __hadd(a[idx], b[idx]);
    }
}

// ---------------- E12: Fused RMSNorm (Warp Shuffle + Shared Memory) ----------------
__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_fp16_warp_kernel(const half* __restrict__ X,
                                         const half* __restrict__ W,
                                         half* __restrict__ Y,
                                         int D,
                                         float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const half* x_row = X + row * D;
    half* y_row = Y + row * D;

    float sum_sq = 0.0f;
    for (int col = tid; col < D; col += blockDim.x) {
        float v = __half2float(x_row[col]);
        sum_sq += v * v;
    }

    // Intra-warp reduction
    sum_sq = warp_reduce_sum(sum_sq);

    // Inter-warp reduction via shared memory (up to 32 warps = 1024 threads)
    __shared__ float smem[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) smem[0] = rsqrtf(total_sq / (float)D + eps);
    }
    __syncthreads();
    float rstd = smem[0];

    for (int col = tid; col < D; col += blockDim.x) {
        float v = __half2float(x_row[col]);
        float w = __half2float(W[col]);
        y_row[col] = __float2half(v * rstd * w);
    }
}

// ---------------- E14: Fused INT8 Weight-Only GEMV (1 Warp per Output Row) ----------------
__global__ void int8_gemv_warp_kernel(const half* __restrict__ X,
                                      const int8_t* __restrict__ QW,
                                      const half* __restrict__ S,
                                      half* __restrict__ Y,
                                      int N,
                                      int K) {
    // 1 warp (32 threads) computes 1 output channel n -> coalesced reads along K
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= N) return;

    const int8_t* w_row = QW + (size_t)warp_global * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __half2float(X[k]) * (float)w_row[k];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[warp_global] = __float2half(acc * __half2float(S[warp_global]));
    }
}

float time_kernel_us(void (*launch)(void*), void* ctx, int warmup = 50, int iters = 300) {
    for (int i = 0; i < warmup; ++i) launch(ctx);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch(ctx);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return (ms * 1000.0f) / (float)iters;
}

struct RmsCtx { const half* X; const half* W; half* Y; int M; int D; float eps; };
void launch_rms(void* p) {
    auto* c = (RmsCtx*)p;
    rmsnorm_fp16_warp_kernel<<<c->M, 256>>>(c->X, c->W, c->Y, c->D, c->eps);
}

struct GemvCtx { const half* X; const int8_t* QW; const half* S; half* Y; int N; int K; };
void launch_gemv(void* p) {
    auto* c = (GemvCtx*)p;
    int warps_per_block = 8; // 256 threads/block
    int blocks = (c->N + warps_per_block - 1) / warps_per_block;
    int8_gemv_warp_kernel<<<blocks, warps_per_block * 32>>>(c->X, c->QW, c->S, c->Y, c->N, c->K);
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, Peak DRAM BW = 504.2 GB/s)\n\n", prop.name, prop.major, prop.minor);

    // --- E11: Vector Add Parity ---
    {
        int n = 1 << 20;
        std::vector<half> ha(n, __float2half(1.5f)), hb(n, __float2half(2.25f)), hc(n);
        half *da, *db, *dc;
        CUDA_CHECK(cudaMalloc(&da, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&db, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dc, n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(da, ha.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        vector_add_fp16_kernel<<<(n + 255) / 256, 256>>>(da, db, dc, n);
        CUDA_CHECK(cudaMemcpy(hc.data(), dc, n * sizeof(half), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int i = 0; i < n; ++i) max_err = fmaxf(max_err, fabsf(__half2float(hc[i]) - 3.75f));
        printf("[E11] CUDA C++ Vector Add (1M FP16) max_abs_err = %.2e\n\n", max_err);
        cudaFree(da); cudaFree(db); cudaFree(dc);
    }

    // --- E12: Fused RMSNorm (D=768, FP16) ---
    printf("[E12] CUDA C++ Warp-Reduction Fused RMSNorm (D=768, FP16)\n");
    int D = 768;
    int Ms[] = {1, 8, 512, 2048, 8192};
    std::vector<half> hw(D);
    for (int j = 0; j < D; ++j) hw[j] = __float2half(0.8f + 0.4f * sinf((float)j));
    half* dw;
    CUDA_CHECK(cudaMalloc(&dw, D * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), D * sizeof(half), cudaMemcpyHostToDevice));

    for (int M : Ms) {
        std::vector<half> hx((size_t)M * D), hy((size_t)M * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(sinf((float)(i % 997) * 0.01f));
        half *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy, hy.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));

        RmsCtx ctx{dx, dw, dy, M, D, 1e-6f};
        float us = time_kernel_us(launch_rms, &ctx);
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Verify row 0 against CPU FP32 reference
        float ss = 0.0f;
        for (int j = 0; j < D; ++j) { float v = __half2float(hx[j]); ss += v * v; }
        float rstd = 1.0f / sqrtf(ss / (float)D + 1e-6f);
        float max_err = 0.0f;
        for (int j = 0; j < D; ++j) {
            float ref = __half2float(hx[j]) * rstd * __half2float(hw[j]);
            max_err = fmaxf(max_err, fabsf(__half2float(hy[j]) - ref));
        }
        double bytes = (double)(2ULL * M * D + D) * 2.0;
        double bw_gbs = bytes / (us * 1e-6) / 1e9;
        printf("  M=%4d | CUDA C++ = %6.2f us | Eff BW = %6.1f GB/s | max_err = %.2e\n", M, us, bw_gbs, max_err);
        cudaFree(dx); cudaFree(dy);
    }
    cudaFree(dw);

    // --- E14: Fused INT8 Weight-Only GEMV (Mini-Llama3-125M B=1 Shapes) ---
    printf("\n[E14] CUDA C++ Warp-Reduction Fused INT8 Weight-Only GEMV (B=1)\n");
    struct Shape { const char* name; int K; int N; };
    Shape shapes[] = {{"Q/O Proj", 768, 768}, {"K/V Proj", 768, 256}, {"FFN Gate/Up", 768, 2048}, {"FFN Down", 2048, 768}};
    for (auto& sh : shapes) {
        std::vector<half> hx(sh.K), hs(sh.N), hy(sh.N);
        std::vector<int8_t> hqw((size_t)sh.N * sh.K);
        for (int k = 0; k < sh.K; ++k) hx[k] = __float2half(0.1f * cosf((float)k));
        for (int n = 0; n < sh.N; ++n) hs[n] = __float2half(0.01f);
        for (size_t i = 0; i < hqw.size(); ++i) hqw[i] = (int8_t)((int)(i % 251) - 125);

        half *dx, *ds, *dy; int8_t *dqw;
        CUDA_CHECK(cudaMalloc(&dx, sh.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&ds, sh.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy, sh.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dqw, hqw.size() * sizeof(int8_t)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), sh.K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, hs.data(), sh.N * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dqw, hqw.data(), hqw.size() * sizeof(int8_t), cudaMemcpyHostToDevice));

        GemvCtx ctx{dx, dqw, ds, dy, sh.N, sh.K};
        float us = time_kernel_us(launch_gemv, &ctx);
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, sh.N * sizeof(half), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int n = 0; n < sh.N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < sh.K; ++k) acc += __half2float(hx[k]) * (float)hqw[(size_t)n * sh.K + k];
            float ref = acc * __half2float(hs[n]);
            max_err = fmaxf(max_err, fabsf(__half2float(hy[n]) - ref));
        }
        double bytes = (double)sh.N * sh.K + (double)(sh.K + 2 * sh.N) * 2.0;
        double bw_gbs = bytes / (us * 1e-6) / 1e9;
        printf("  %-12s (%4d->%4d) | CUDA C++ = %6.2f us | Eff BW = %6.1f GB/s | max_err = %.2e\n",
               sh.name, sh.K, sh.N, us, bw_gbs, max_err);
        cudaFree(dx); cudaFree(ds); cudaFree(dy); cudaFree(dqw);
    }
    return 0;
}
