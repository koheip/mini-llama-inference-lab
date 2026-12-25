"""
Mini-Llama Inference Lab — Custom GPU Kernels in Triton (RTX 4070 Ti, Ada Lovelace)

Implements:
  - Phase 1: Vector Add (educational coalesced memory access baseline)
  - Phase 2: Fused RMSNorm (single DRAM read/write per row, FP32 accumulation in SRAM)
  - Phase 3: Fused SwiGLU elementwise activation (silu(gate) * up in a single kernel)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
    return out


@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x_row,
    stride_y_row,
    N_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused RMSNorm: 1 program per row, single DRAM read of X & W, FP32 reduction in registers."""
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N_COLS

    x_ptrs = X_ptr + row_idx * stride_x_row + col_offsets
    w_ptrs = W_ptr + col_offsets
    y_ptrs = Y_ptr + row_idx * stride_y_row + col_offsets

    # Load in FP16/BF16 and upcast to FP32 for numerically stable variance reduction
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N_COLS
    rstd = tl.rsqrt(mean_sq + EPS)
    y = x * rstd * w

    tl.store(y_ptrs, y.to(X_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Drop-in Fused RMSNorm for tensors of shape (..., D)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.contiguous().view(-1, D)
    M = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(D)
    _rmsnorm_fwd_kernel[(M,)](
        x_2d,
        weight,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        N_COLS=D,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y_2d.view(orig_shape)


@triton.jit
def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Fused SwiGLU elementwise: out = (gate * sigmoid(gate)) * up in a single DRAM pass."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    g = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    out = silu_g * u

    tl.store(out_ptr + offsets, out.to(gate_ptr.dtype.element_ty), mask=mask)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = gate_c.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _swiglu_fwd_kernel[grid](gate_c, up_c, out, n_elements, BLOCK_SIZE=1024)
    return out
