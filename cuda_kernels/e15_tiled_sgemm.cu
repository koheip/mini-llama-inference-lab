/*
 * Mini-Llama CUDA Kernel Lab — E15: Naive vs. Shared-Memory Tiled SGEMM vs. cuBLAS
 * Demonstrates classic GPU memory hierarchy optimization on RTX 4070 Ti (sm_89):
 *   1. Naive Global-Memory SGEMM (every thread reads K elements from DRAM)
 *   2. 32x32 Shared-Memory Tiled SGEMM (__shared__ float As[32][32], Bs[32][32] -> 32x DRAM traffic cut)
 *   3. NVIDIA cuBLAS (cublasSgemm) reference
 *
 * Compile (WSL2 Ubuntu):
 *   nvcc -O3 -arch=sm_89 e15_tiled_sgemm.cu -lcublas -o /tmp/e15_tiled_sgemm
 */
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define TILE 32

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

__global__ void sgemm_naive_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

__global__ void sgemm_tiled_smem_kernel(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int N) {
    __shared__ float As[TILE][TILE + 1];  // +1 padding avoids shared-memory bank conflicts
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== E15: Native CUDA C++ SGEMM (Naive vs. 32x32 Shared Memory Tiled vs. cuBLAS) ===\n");
    printf("GPU: %s (SM %d.%d)\n\n", prop.name, prop.major, prop.minor);
    printf("%-10s | %12s | %12s | %12s | %10s | %9s\n",
           "Size", "Naive TFLOPS", "Tiled TFLOPS", "cuBLAS TFLOPS", "Tiled/Naive", "MaxErr");
    printf("--------------------------------------------------------------------------------\n");

    cublasHandle_t handle;
    cublasCreate(&handle);
    int sizes[] = {512, 1024, 2048};

    for (int N : sizes) {
        size_t bytes = (size_t)N * N * sizeof(float);
        std::vector<float> hA(N * N), hB(N * N), hC_tiled(N * N), hC_ref(N * N);
        for (int i = 0; i < N * N; ++i) {
            hA[i] = 0.01f * (float)((i % 19) - 9);
            hB[i] = 0.01f * (float)(((i * 7) % 17) - 8);
        }
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        cudaEvent_t s, e;
        cudaEventCreate(&s); cudaEventCreate(&e);
        int iters = (N >= 2048) ? 20 : 50;
        double flops = 2.0 * (double)N * N * N;

        // 1. Naive
        sgemm_naive_kernel<<<grid, block>>>(dA, dB, dC, N);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i) sgemm_naive_kernel<<<grid, block>>>(dA, dB, dC, N);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_naive = 0; cudaEventElapsedTime(&ms_naive, s, e);
        double tf_naive = flops / ((ms_naive / iters) * 1e-3) / 1e12;

        // 2. Shared Memory Tiled
        sgemm_tiled_smem_kernel<<<grid, block>>>(dA, dB, dC, N);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i) sgemm_tiled_smem_kernel<<<grid, block>>>(dA, dB, dC, N);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_tiled = 0; cudaEventElapsedTime(&ms_tiled, s, e);
        double tf_tiled = flops / ((ms_tiled / iters) * 1e-3) / 1e12;
        CUDA_CHECK(cudaMemcpy(hC_tiled.data(), dC, bytes, cudaMemcpyDeviceToHost));

        // 3. cuBLAS (row-major C = A*B <=> col-major C^T = B^T * A^T)
        float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int i = 0; i < iters; ++i)
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dB, N, dA, N, &beta, dC, N);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms_cublas = 0; cudaEventElapsedTime(&ms_cublas, s, e);
        double tf_cublas = flops / ((ms_cublas / iters) * 1e-3) / 1e12;
        CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC, bytes, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int i = 0; i < N * N; ++i) max_err = fmaxf(max_err, fabsf(hC_tiled[i] - hC_ref[i]));

        printf("%4dx%-4d  | %12.2f | %12.2f | %13.2f | %9.2fx | %9.2e\n",
               N, N, tf_naive, tf_tiled, tf_cublas, tf_tiled / tf_naive, max_err);

        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    cublasDestroy(handle);
    return 0;
}
