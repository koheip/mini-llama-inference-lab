/*
 * E17 Nsight Compute Profiling Target (no libcublas dependency for clean WSL2 ncu profiling).
 * Launches our exact E15 (Naive, Tiled, RegBlock8x8 at 2048x2048) and E16/E19 (WMMA at 4096x4096).
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>

using namespace nvcuda;
#define TILE 32

__global__ void sgemm_naive_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N && c < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) acc += A[r * N + k] * B[k * N + c];
        C[r * N + c] = acc;
    }
}

__global__ void sgemm_tiled_smem_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    __shared__ float As[TILE][TILE + 1], Bs[TILE][TILE + 1];
    int r = blockIdx.y * TILE + threadIdx.y, c = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < N / TILE; ++t) {
        As[threadIdx.y][threadIdx.x] = A[r * N + t * TILE + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * N + c];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[r * N + c] = acc;
}

__global__ void sgemm_regblock_8x8_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[BK][BM], Bs[BK][BN];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int br = blockIdx.y * BM, bc = blockIdx.x * BN;
    float regC[TM][TN] = {0.0f}, regA[TM], regB[TN];
    int ar = tid / 2, ac = (tid % 2) * 4, br2 = tid / 32, bc2 = (tid % 32) * 4;
    for (int k0 = 0; k0 < N; k0 += BK) {
        float4 a4 = reinterpret_cast<const float4*>(&A[(br + ar) * N + (k0 + ac)])[0];
        As[ac][ar] = a4.x; As[ac+1][ar] = a4.y; As[ac+2][ar] = a4.z; As[ac+3][ar] = a4.w;
        reinterpret_cast<float4*>(&Bs[br2][bc2])[0] = reinterpret_cast<const float4*>(&B[(k0 + br2) * N + (bc + bc2)])[0];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) regA[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; ++n) regB[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n) regC[m][n] += regA[m] * regB[n];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int r = br + ty * TM + m, c0 = bc + tx * TN;
        reinterpret_cast<float4*>(&C[r * N + c0])[0] = make_float4(regC[m][0], regC[m][1], regC[m][2], regC[m][3]);
        reinterpret_cast<float4*>(&C[r * N + c0 + 4])[0] = make_float4(regC[m][4], regC[m][5], regC[m][6], regC[m][7]);
    }
}

__global__ void wmma_direct_4096_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int N) {
    int wid = threadIdx.x >> 5, wm = wid / 2, wn = wid % 2;
    int cr = blockIdx.y * 32 + wm * 16, cc = blockIdx.x * 32 + wn * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
    wmma::fill_fragment(cf, 0.0f);
    for (int k = 0; k < N; k += 16) {
        wmma::load_matrix_sync(af, A + cr * N + k, N);
        wmma::load_matrix_sync(bf, B + k * N + cc, N);
        wmma::mma_sync(cf, af, bf, cf);
    }
    __shared__ float sm[4][256];
    wmma::store_matrix_sync(sm[wid], cf, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x & 31; i < 256; i += 32) C[(cr + i / 16) * N + (cc + i % 16)] = __float2half(sm[wid][i]);
}

__global__ void wmma_smem_4096_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int N) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    __shared__ half As[BM][BK + PAD], Bs[BK][BN + PAD];
    int tid = threadIdx.x, wid = tid >> 5, wm = wid / 2, wn = wid % 2;
    int br = blockIdx.y * BM, bc = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(cf[i][j], 0.0f);
    for (int k0 = 0; k0 < N; k0 += BK) {
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 128;
            reinterpret_cast<int4*>(&As[idx / 4][(idx % 4) * 8])[0] = reinterpret_cast<const int4*>(&A[(br + idx / 4) * N + (k0 + (idx % 4) * 8)])[0];
            reinterpret_cast<int4*>(&Bs[idx / 8][(idx % 8) * 8])[0] = reinterpret_cast<const int4*>(&B[(k0 + idx / 8) * N + (bc + (idx % 8) * 8)])[0];
        }
        __syncthreads();
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(af[i], &As[wm * 32 + i * 16][ks], BK + PAD);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(bf[j], &Bs[ks][wn * 32 + j * 16], BN + PAD);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::mma_sync(cf[i][j], af[i], bf[j], cf[i][j]);
        }
        __syncthreads();
    }
    __shared__ float sm[4][256];
    int lane = tid & 31;
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(sm[wid], cf[i][j], 16, wmma::mem_row_major); __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) C[(br + wm * 32 + i * 16 + idx / 16) * N + (bc + wn * 32 + j * 16 + idx % 16)] = __float2half(sm[wid][idx]);
        __syncwarp();
    }
}

int main() {
    int N32 = 2048;
    float *dA, *dB, *dC;
    size_t sz32 = (size_t)N32 * N32 * sizeof(float);
    cudaMalloc(&dA, sz32); cudaMalloc(&dB, sz32); cudaMalloc(&dC, sz32);
    cudaMemset(dA, 0x3c, sz32); cudaMemset(dB, 0x3c, sz32); cudaMemset(dC, 0, sz32);
    sgemm_naive_kernel<<<dim3(N32/32, N32/32), dim3(32, 32)>>>(dA, dB, dC, N32);
    sgemm_tiled_smem_kernel<<<dim3(N32/32, N32/32), dim3(32, 32)>>>(dA, dB, dC, N32);
    sgemm_regblock_8x8_kernel<<<dim3(N32/128, N32/128), dim3(16, 16)>>>(dA, dB, dC, N32);
    cudaDeviceSynchronize();
    cudaFree(dA); cudaFree(dB); cudaFree(dC);

    int N16 = 4096;
    half *hA, *hB, *hC;
    size_t sz16 = (size_t)N16 * N16 * sizeof(half);
    cudaMalloc(&hA, sz16); cudaMalloc(&hB, sz16); cudaMalloc(&hC, sz16);
    cudaMemset(hA, 0x38, sz16); cudaMemset(hB, 0x38, sz16); cudaMemset(hC, 0, sz16);
    wmma_direct_4096_kernel<<<dim3(N16/32, N16/32), 128>>>(hA, hB, hC, N16);
    wmma_smem_4096_kernel<<<dim3(N16/64, N16/64), 128>>>(hA, hB, hC, N16);
    cudaDeviceSynchronize();
    cudaFree(hA); cudaFree(hB); cudaFree(hC);
    return 0;
}
