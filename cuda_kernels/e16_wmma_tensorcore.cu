/*
 * Mini-Llama CUDA Kernel Lab — E16: Native CUDA C++ Tensor Core FP16 GEMM (WMMA API)
 * Uses hardware Tensor Core MMA instructions via <mma.h> (nvcuda::wmma):
 *   - 16x16x16 FP16 inputs -> FP32 accumulator -> FP16 output
 *   - Each warp computes a 16x16 output tile (4 warps/block -> 32x32 output tile per block)
 *   - Benchmarks against NVIDIA cuBLAS Tensor Core GEMM (cublasGemmEx, CUBLAS_COMPUTE_32F)
 *
 * Compile (WSL2 Ubuntu):
 *   nvcc -O3 -arch=sm_89 e16_wmma_tensorcore.cu -lcublas -o /tmp/e16_wmma_tensorcore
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

// 4 warps (128 threads) per block -> 2x2 grid of 16x16 WMMA tiles = 32x32 output tile per block
__global__ void wmma_fp16_gemm_kernel(const half* __restrict__ A,
                                      const half* __restrict__ B,
                                      half* __restrict__ C,
                                      int M, int N, int K) {
    int warp_id = threadIdx.x >> 5;  // 0..3
    int warp_m = warp_id / 2;        // 0 or 1
    int warp_n = warp_id % 2;        // 0 or 1

    int c_row = blockIdx.y * 32 + warp_m * 16;
    int c_col = blockIdx.x * 32 + warp_n * 16;
    if (c_row >= M || c_col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + c_row * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + c_col, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Store FP32 accumulator fragment into FP16 output via shared memory
    __shared__ float smem_c[4][256];
    wmma::store_matrix_sync(smem_c[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = threadIdx.x & 31;
    for (int i = lane; i < 256; i += 32) {
        int r = i / 16;
        int c = i % 16;
        C[(c_row + r) * N + (c_col + c)] = __float2half(smem_c[warp_id][i]);
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== E16: Native CUDA C++ Tensor Core WMMA (FP16->FP32 acc) vs. cuBLAS Tensor Core ===\n");
    printf("GPU: %s (SM %d.%d, FP16 Tensor Core Peak = 80.1 TFLOPS)\n\n", prop.name, prop.major, prop.minor);
    printf("%-10s | %14s | %14s | %11s | %9s\n",
           "Size", "WMMA TFLOPS", "cuBLAS TFLOPS", "% of cuBLAS", "MaxErr");
    printf("------------------------------------------------------------------------\n");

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
        dim3 grid(N / 32, N / 32);
        cudaEvent_t s, e;
        cudaEventCreate(&s); cudaEventCreate(&e);
        int iters = (N >= 4096) ? 20 : 50;
        double flops = 2.0 * (double)N * N * N;

        // 1. Custom CUDA C++ WMMA Tensor Core
        wmma_fp16_gemm_kernel<<<grid, block>>>(dA, dB, dC, N, N, N);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i) wmma_fp16_gemm_kernel<<<grid, block>>>(dA, dB, dC, N, N, N);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_wmma = 0; cudaEventElapsedTime(&ms_wmma, s, e);
        double tf_wmma = flops / ((ms_wmma / iters) * 1e-3) / 1e12;
        CUDA_CHECK(cudaMemcpy(hC_wmma.data(), dC, bytes, cudaMemcpyDeviceToHost));

        // 2. cuBLAS Tensor Core (row-major C = A*B <=> col-major C^T = B^T * A^T)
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

        printf("%4dx%-4d  | %14.1f | %14.1f | %10.1f%% | %9.2e\n",
               N, N, tf_wmma, tf_cublas, 100.0 * tf_wmma / tf_cublas, max_err);

        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    cublasDestroy(handle);
    return 0;
}
