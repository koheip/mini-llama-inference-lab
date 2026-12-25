/*
 * Mini-Llama Inference Lab — E18: PyTorch CUDA C++ Extension
 * Exposes our hand-written CUDA C++ kernels (Warp-Shuffle RMSNorm & Warp-Reduction Fused INT8 GEMV)
 * directly to PyTorch with:
 *   - at::cuda::getCurrentCUDAStream() (full CUDA Graph Capture compatibility!)
 *   - Strict TORCH_CHECK validation (CUDA device, FP16/INT8 dtype, contiguous layout, shapes)
 *   - C10_CUDA_KERNEL_LAUNCH_CHECK() error handling
 */
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_fp16_ext_kernel(const half* __restrict__ X,
                                        const half* __restrict__ W,
                                        half* __restrict__ Y,
                                        int D,
                                        float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const half* x_row = X + (size_t)row * D;
    half* y_row = Y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int col = tid; col < D; col += blockDim.x) {
        float v = __half2float(x_row[col]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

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

__global__ void int8_gemv_ext_kernel(const half* __restrict__ X,
                                     const int8_t* __restrict__ QW,
                                     const half* __restrict__ S,
                                     half* __restrict__ Y,
                                     int N,
                                     int K) {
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

torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && weight.scalar_type() == torch::kFloat16,
                "x and weight must be float16");
    auto x_c = x.contiguous();
    auto w_c = weight.contiguous();
    int64_t D = x_c.size(-1);
    TORCH_CHECK(w_c.numel() == D, "weight size must match x.size(-1)");
    int64_t M = x_c.numel() / D;

    auto y = torch::empty_like(x_c);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rmsnorm_fp16_ext_kernel<<<(int)M, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        (int)D,
        (float)eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor int8_gemv_cuda(torch::Tensor x, torch::Tensor qweight, torch::Tensor scale) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scale.is_cuda(), "All inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && scale.scalar_type() == torch::kFloat16,
                "x and scale must be float16");
    TORCH_CHECK(qweight.scalar_type() == torch::kInt8, "qweight must be int8");
    TORCH_CHECK(qweight.dim() == 2, "qweight must be 2D (N, K)");

    auto x_c = x.contiguous();
    auto qw_c = qweight.contiguous();
    auto s_c = scale.contiguous();
    int64_t N = qw_c.size(0);
    int64_t K = qw_c.size(1);
    TORCH_CHECK(x_c.numel() == K, "int8_gemv_cuda requires B=1 (x.numel() == K)");
    TORCH_CHECK(s_c.numel() == N, "scale size must match N");

    auto out_sizes = x.sizes().vec();
    out_sizes.back() = N;
    auto y = torch::empty(out_sizes, x.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int warps_per_block = 8;
    int blocks = ((int)N + warps_per_block - 1) / warps_per_block;
    int8_gemv_ext_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        qw_c.data_ptr<int8_t>(),
        reinterpret_cast<const half*>(s_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        (int)N,
        (int)K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_cuda", &rmsnorm_cuda, "Fused FP16 RMSNorm (CUDA C++, Warp Shuffle)");
    m.def("int8_gemv_cuda", &int8_gemv_cuda, "Fused INT8 Weight-Only GEMV (CUDA C++, Warp Reduction)");
}
