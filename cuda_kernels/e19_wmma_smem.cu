/*
 * Mini-Llama CUDA Kernel Lab — E19: Shared-Memory Staged CUDA C++ Tensor Core WMMA GEMM
 * Optimizes E16 (12.9 TFLOPS direct global WMMA) via:
 *   - Block tile: BM=64, BN=64, BK=32 staged in Shared Memory with +8 half padding (bank-conflict-free)
 *   - Vectorized 128-bit (int4 = 8 halfs) coalesced global -> Shared Memory loads
 *   - 4 warps (128 threads) per block; each warp computes 2x2 = four 16x16 WMMA tiles (32x32 output)
 *     for 2x higher register reuse per Shared Memory load!
 *
 * Compile (WSL2 Ubuntu):
 *   nvcc -O3 -arch=sm_89 e19_wmma_smem.cu -lcublas -o /tmp/e19_wmma_smem
 */
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace nvcuda;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

__global__ void wmma_smem_64x64_kernel(const half* __restrict__ A,
                                       const half* __restrict__ B,
                                       half* __restrict__ C,
                                       int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int PAD = 8;  // 8 halfs = 16 bytes -> preserves 128-bit alignment & avoids bank conflicts
    __shared__ half As[BM][BK + PAD];
    __shared__ half Bs[BK][BN + PAD];

    int tid = threadIdx.x;        // 0..127
    int warp_id = tid >> 5;       // 0..3
    int warp_m = warp_id / 2;     // 0 or 1 (32 rows each)
    int warp_n = warp_id % 2;     // 0 or 1 (32 cols each)

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    // Each warp holds 2x2 accumulator fragments (32x32 output tile)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    // 128 threads load BM*BK = 2048 halfs = 256 int4s -> 2 int4 loads per thread
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = tid + step * 128;  // 0..255
            int a_r = idx / 4;           // 0..63
            int a_c = (idx % 4) * 8;     // 0, 8, 16, 24
            reinterpret_cast<int4*>(&As[a_r][a_c])[0] =
                reinterpret_cast<const int4*>(&A[(block_row + a_r) * K + (k0 + a_c)])[0];

            int b_r = idx / 8;           // 0..31
            int b_c = (idx % 8) * 8;     // 0, 8, ..., 56
            reinterpret_cast<int4*>(&Bs[b_r][b_c])[0] =
                reinterpret_cast<const int4*>(&B[(k0 + b_r) * N + (block_col + b_c)])[0];
        }
        __syncthreads();

        // K=32 -> 2 steps of 16
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];

            #pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(a_frag[i], &As[warp_m * 32 + i * 16][ks], BK + PAD);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(b_frag[j], &Bs[ks][warp_n * 32 + j * 16], BN + PAD);

            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }

    // Store via shared memory (reuse As/Bs region as float buffer? Use dedicated smem_out)
    __shared__ float smem_out[4][256];
    int lane = tid & 31;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(smem_out[warp_id], c_frag[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int base_r = block_row + warp_m * 32 + i * 16;
            int base_c = block_col + warp_n * 32 + j * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                C[(base_r + idx / 16) * N + (base_c + idx % 16)] = __float2half(smem_out[warp_id][idx]);
            }
            __syncwarp();
        }
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== E19: Shared-Memory Staged CUDA C++ WMMA (64x64x32, 2x2/warp, int4) vs. cuBLAS ===\n");
    printf("GPU: %s (SM %d.%d, FP16 Tensor Core Peak = 80.1 TFLOPS)\n\n", prop.name, prop.major, prop.minor);
    printf("%-10s | %16s | %14s | %11s | %9s\n",
           "Size", "E19 WMMA TFLOPS", "cuBLAS TFLOPS", "% of cuBLAS", "MaxErr");
    printf("--------------------------------------------------------------------------\n");

    cublasHandle_t handle;
    cublasCreate(&handle);
    int sizes[] = {512, 1024, 2048, 4096};

    for (int N : sizes) {
        size_t bytes = (size_t)N * N * sizeof(half);
        std::vector<half> hA(N * N), hB(N * N), hC_wmma(N * N), hC_ref(N * N);
        for (int i = 0; i < N * N; ++i) {
            hA[i] = __float2half(0.02f * (float)((i % 13) - 6));
            hB[i] = __float2half(0.02f * (float)(((i * 5) % 11) - 5));
        }
        half *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        dim3 block(128);
        dim3 grid(N / 64, N / 64);
        cudaEvent_t s, e;
        cudaEventCreate(&s); cudaEventCreate(&e);
        int iters = (N >= 4096) ? 20 : 50;
        double flops = 2.0 * (double)N * N * N;

        wmma_smem_64x64_kernel<<<grid, block>>>(dA, dB, dC, N, N, N);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i) wmma_smem_64x64_kernel<<<grid, block>>>(dA, dB, dC, N, N, N);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_wmma = 0; cudaEventElapsedTime(&ms_wmma, s, e);
        double tf_wmma = flops / ((ms_wmma / iters) * 1e-3) / 1e12;
        CUDA_CHECK(cudaMemcpy(hC_wmma.data(), dC, bytes, cudaMemcpyDeviceToHost));

        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                     &alpha, dB, CUDA_R_16F, N, dA, CUDA_R_16F, N,
                     &beta, dC, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i) {
            cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                         &alpha, dB, CUDA_R_16F, N, dA, CUDA_R_16F, N,
                         &beta, dC, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_cublas = 0; cudaEventElapsedTime(&ms_cublas, s, e);
        double tf_cublas = flops / ((ms_cublas / iters) * 1e-3) / 1e12;
        CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC, bytes, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int i = 0; i < N * N; ++i)
            max_err = fmaxf(max_err, fabsf(__half2float(hC_wmma[i]) - __half2float(hC_ref[i])));

        printf("%4dx%-4d  | %16.1f | %14.1f | %10.1f%% | %9.2e\n",
               N, N, tf_wmma, tf_cublas, 100.0 * tf_wmma / tf_cublas, max_err);

        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    cublasDestroy(handle);
    return 0;
}
