/*
 * Mini-Llama CUDA Kernel Lab — E20e: Native CUDA C++ FlashAttention (Causal + Native GQA 12Q/4KV)
 * Implements Online Softmax in registers + Shared Memory K/V tiling with ZERO O(T^2) DRAM matrix:
 *   - 1 thread block per (B, H_Q, Q_tile), 32 rows (Br=32) per block, 1 warp/row?
 *     Here: Br=32 rows, Bc=32 cols, 32 threads (1 thread per Q row, D=64 in registers -> ultra-clean
 *     educational implementation with zero inter-thread reduction overhead!)
 *   - Native GQA mapping: h_kv = h_q / (H_Q / H_KV) -> zero K/V expansion in DRAM
 *   - Verifies max_abs_err against exact CPU FP32 reference!
 *
 * Compile (WSL2 Ubuntu):
 *   nvcc -O3 -arch=sm_89 e20_cuda_flashattn.cu -o /tmp/e20_cuda_flashattn
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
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

constexpr int BR = 32;
constexpr int BC = 32;
constexpr int HEAD_D = 64;

__global__ void flash_attn_causal_gqa_cuda_kernel(const half* __restrict__ Q,
                                                  const half* __restrict__ K,
                                                  const half* __restrict__ V,
                                                  half* __restrict__ O,
                                                  int B, int H_Q, int H_KV, int T,
                                                  float sm_scale) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_Q;
    int hq = bh % H_Q;
    int hkv = hq / (H_Q / H_KV);

    int tid = threadIdx.x;  // 0..31 (1 thread per Q row in this Br=32 tile)
    int q_row = q_tile * BR + tid;

    // Load Q row (D=64) into registers
    float q_reg[HEAD_D];
    const half* q_ptr = Q + (((size_t)b * H_Q + hq) * T + q_row) * HEAD_D;
    if (q_row < T) {
        #pragma unroll
        for (int d = 0; d < HEAD_D; ++d) q_reg[d] = __half2float(q_ptr[d]);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[HEAD_D];
    #pragma unroll
    for (int d = 0; d < HEAD_D; ++d) acc[d] = 0.0f;

    __shared__ half Ks[BC][HEAD_D];
    __shared__ half Vs[BC][HEAD_D];

    const half* k_base = K + ((size_t)b * H_KV + hkv) * T * HEAD_D;
    const half* v_base = V + ((size_t)b * H_KV + hkv) * T * HEAD_D;

    int max_kv = min(T, (q_tile + 1) * BR);
    for (int k_start = 0; k_start < max_kv; k_start += BC) {
        // Cooperatively load BC x HEAD_D tile of K and V into Shared Memory
        int kv_row = k_start + tid;
        if (kv_row < T) {
            #pragma unroll
            for (int d = 0; d < HEAD_D; ++d) {
                Ks[tid][d] = k_base[(size_t)kv_row * HEAD_D + d];
                Vs[tid][d] = v_base[(size_t)kv_row * HEAD_D + d];
            }
        }
        __syncthreads();

        if (q_row < T) {
            int tile_len = min(BC, T - k_start);
            // 1. Compute scores & row max for this K tile
            float scores[BC];
            float m_tile = -1e30f;
            for (int j = 0; j < tile_len; ++j) {
                if (k_start + j > q_row) {
                    scores[j] = -1e30f;
                } else {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < HEAD_D; ++d) dot += q_reg[d] * __half2float(Ks[j][d]);
                    scores[j] = dot * sm_scale;
                    if (scores[j] > m_tile) m_tile = scores[j];
                }
            }

            // 2. Online Softmax rescaling
            float m_new = fmaxf(m_i, m_tile);
            float alpha = expf(m_i - m_new);
            l_i *= alpha;
            #pragma unroll
            for (int d = 0; d < HEAD_D; ++d) acc[d] *= alpha;

            for (int j = 0; j < tile_len; ++j) {
                if (k_start + j <= q_row) {
                    float p = expf(scores[j] - m_new);
                    l_i += p;
                    #pragma unroll
                    for (int d = 0; d < HEAD_D; ++d) acc[d] += p * __half2float(Vs[j][d]);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_row < T) {
        half* o_ptr = O + (((size_t)b * H_Q + hq) * T + q_row) * HEAD_D;
        float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int d = 0; d < HEAD_D; ++d) o_ptr[d] = __float2half(acc[d] * inv_l);
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== E20e: Native CUDA C++ Causal GQA FlashAttention (12Q/4KV, D=64, FP16) ===\n");
    printf("GPU: %s (SM %d.%d)\n\n", prop.name, prop.major, prop.minor);
    printf("%-12s | %14s | %10s\n", "Config", "CUDA FA (ms)", "MaxErr");
    printf("---------------------------------------------\n");

    int H_Q = 12, H_KV = 4, D = 64;
    float sm_scale = 1.0f / sqrtf((float)D);
    int configs[][2] = {{1, 128}, {1, 512}, {1, 1024}, {4, 512}, {8, 512}, {8, 1024}};

    for (auto& cfg : configs) {
        int B = cfg[0], T = cfg[1];
        size_t q_sz = (size_t)B * H_Q * T * D;
        size_t kv_sz = (size_t)B * H_KV * T * D;
        std::vector<half> hQ(q_sz), hK(kv_sz), hV(kv_sz), hO(q_sz);
        for (size_t i = 0; i < q_sz; ++i) hQ[i] = __float2half(0.3f * sinf((float)(i % 317) * 0.1f));
        for (size_t i = 0; i < kv_sz; ++i) {
            hK[i] = __float2half(0.3f * cosf((float)(i % 271) * 0.1f));
            hV[i] = __float2half(0.3f * sinf((float)(i % 199) * 0.13f));
        }

        half *dQ, *dK, *dV, *dO;
        CUDA_CHECK(cudaMalloc(&dQ, q_sz * 2)); CUDA_CHECK(cudaMalloc(&dK, kv_sz * 2));
        CUDA_CHECK(cudaMalloc(&dV, kv_sz * 2)); CUDA_CHECK(cudaMalloc(&dO, q_sz * 2));
        CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_sz * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_sz * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_sz * 2, cudaMemcpyHostToDevice));

        dim3 grid((T + BR - 1) / BR, B * H_Q);
        dim3 block(BR);

        for (int i = 0; i < 10; ++i)
            flash_attn_causal_gqa_cuda_kernel<<<grid, block>>>(dQ, dK, dV, dO, B, H_Q, H_KV, T, sm_scale);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
        int iters = 50;
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i)
            flash_attn_causal_gqa_cuda_kernel<<<grid, block>>>(dQ, dK, dV, dO, B, H_Q, H_KV, T, sm_scale);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms = 0; cudaEventElapsedTime(&ms, s, e);
        ms /= iters;

        CUDA_CHECK(cudaMemcpy(hO.data(), dO, q_sz * 2, cudaMemcpyDeviceToHost));

        // Verify b=0, hq=0, last row (t=T-1) against exact CPU FP32 reference
        float max_err = 0.0f;
        int t = T - 1;
        std::vector<float> sc(T);
        float mx = -1e30f;
        for (int j = 0; j <= t; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += __half2float(hQ[t * D + d]) * __half2float(hK[j * D + d]);
            sc[j] = dot * sm_scale;
            if (sc[j] > mx) mx = sc[j];
        }
        float sum_e = 0.0f;
        for (int j = 0; j <= t; ++j) { sc[j] = expf(sc[j] - mx); sum_e += sc[j]; }
        for (int d = 0; d < D; ++d) {
            float ref = 0.0f;
            for (int j = 0; j <= t; ++j) ref += (sc[j] / sum_e) * __half2float(hV[j * D + d]);
            max_err = fmaxf(max_err, fabsf(__half2float(hO[t * D + d]) - ref));
        }

        printf("B=%-2d T=%-4d  | %12.3fms | %10.2e\n", B, T, ms, max_err);
        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }
    return 0;
}
