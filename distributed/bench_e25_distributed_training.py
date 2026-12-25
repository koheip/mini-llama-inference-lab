"""
Mini-Llama Inference Lab — E25: Distributed Training from Scratch (Gloo, world_size=2, $0)
Verifies numerical agreement within tolerance (< 5e-5) for BACKWARD gradients & post-AdamW weights:
  1. E25a/b: Manual Data Parallel (DP=2) with Gradient AllReduce(AVG) + AdamW Optimizer Step
  2. E25c  : Megatron-LM Tensor Parallelism (TP=2) Backward Gradient Parity (Column+Row Parallel)
  3. E25d  : 2-Stage Pipeline Parallelism (PP=2) Backward Gradient Propagation (send/recv grad_output)
"""
import copy
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 512):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _AllReduceSum(torch.autograd.Function):
    """Identity in backward (since input is already replicated on both ranks), AllReduce(SUM) in forward."""
    @staticmethod
    def forward(ctx, x):
        y = x.clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


class _CopyToTPRegion(torch.autograd.Function):
    """Identity in forward, AllReduce(SUM) in backward for Column-Parallel input gradient."""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out.clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g


def worker(rank: int, world_size: int, out_dict):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29512"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # ---------------- E25a/b: Manual Data Parallel (DP=2) + AdamW Weight Parity ----------------
    torch.manual_seed(42)
    ref_dp = SwiGLUMLP(256, 512)
    dp_model = copy.deepcopy(ref_dp)
    x_full = torch.randn(8, 256)
    y_target = torch.randn(8, 256)

    # Single-process reference step
    opt_ref = torch.optim.AdamW(ref_dp.parameters(), lr=1e-2)
    F.mse_loss(ref_dp(x_full), y_target).backward()
    ref_grads = [p.grad.clone() for p in ref_dp.parameters()]
    opt_ref.step()

    # Manual DP=2 step: each rank gets half the batch -> AllReduce(AVG) gradients -> AdamW step
    opt_dp = torch.optim.AdamW(dp_model.parameters(), lr=1e-2)
    x_sub = x_full[rank * 4 : (rank + 1) * 4]
    y_sub = y_target[rank * 4 : (rank + 1) * 4]
    F.mse_loss(dp_model(x_sub), y_sub).backward()
    for p in dp_model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world_size
    dp_grad_err = max((p.grad - rg).abs().max().item() for p, rg in zip(dp_model.parameters(), ref_grads))
    opt_dp.step()
    dp_weight_err = max((p - rp).abs().max().item() for p, rp in zip(dp_model.parameters(), ref_dp.parameters()))

    # ---------------- E25c: Megatron-LM Tensor Parallelism (TP=2) Backward Parity ----------------
    torch.manual_seed(77)
    ref_tp = SwiGLUMLP(256, 512)
    x_tp = torch.randn(4, 256, requires_grad=True)
    y_tp_ref = ref_tp(x_tp)
    y_tp_ref.pow(2).mean().backward()

    half_ff = 256
    lo, hi = rank * half_ff, (rank + 1) * half_ff
    w_g = nn.Parameter(ref_tp.w_gate.weight[lo:hi, :].detach().clone())
    w_u = nn.Parameter(ref_tp.w_up.weight[lo:hi, :].detach().clone())
    w_d = nn.Parameter(ref_tp.w_down.weight[:, lo:hi].detach().clone())
    x_in = x_tp.detach().clone().requires_grad_(True)

    x_col = _CopyToTPRegion.apply(x_in)
    h_loc = F.silu(F.linear(x_col, w_g)) * F.linear(x_col, w_u)
    y_tp = _AllReduceSum.apply(F.linear(h_loc, w_d))
    y_tp.pow(2).mean().backward()

    tp_grad_err = max(
        (w_g.grad - ref_tp.w_gate.weight.grad[lo:hi, :]).abs().max().item(),
        (w_u.grad - ref_tp.w_up.weight.grad[lo:hi, :]).abs().max().item(),
        (w_d.grad - ref_tp.w_down.weight.grad[:, lo:hi]).abs().max().item(),
        (x_in.grad - x_tp.grad).abs().max().item(),
    )

    # ---------------- E25d: 2-Stage Pipeline Parallelism (PP=2) Backward Parity ----------------
    torch.manual_seed(99)
    s0_ref, s1_ref = SwiGLUMLP(256, 512), SwiGLUMLP(256, 512)
    x_pp = torch.randn(4, 256)
    h1_ref = s1_ref(s0_ref(x_pp))
    h1_ref.pow(2).mean().backward()

    if rank == 0:
        s0 = copy.deepcopy(s0_ref)
        act = s0(x_pp)
        dist.send(act.detach().contiguous(), dst=1)
        grad_act = torch.empty_like(act)
        dist.recv(grad_act, src=1)
        act.backward(grad_act)
        pp_s0_err = max((p.grad - rp.grad).abs().max().item() for p, rp in zip(s0.parameters(), s0_ref.parameters()))
        out_dict["pp_stage0_grad_err"] = float(pp_s0_err)
    else:
        s1 = copy.deepcopy(s1_ref)
        act_in = torch.empty_like(x_pp)
        dist.recv(act_in, src=0)
        act_in.requires_grad_(True)
        out = s1(act_in)
        out.pow(2).mean().backward()
        dist.send(act_in.grad.contiguous(), dst=0)
        pp_s1_err = max((p.grad - rp.grad).abs().max().item() for p, rp in zip(s1.parameters(), s1_ref.parameters()))
        out_dict["dp_grad_err"] = float(dp_grad_err)
        out_dict["dp_post_adamw_weight_err"] = float(dp_weight_err)
        out_dict["tp_backward_grad_err"] = float(tp_grad_err)
        out_dict["pp_stage1_grad_err"] = float(pp_s1_err)

    dist.destroy_process_group()


def main():
    mgr = mp.Manager()
    out_dict = mgr.dict()
    mp.spawn(worker, args=(2, out_dict), nprocs=2, join=True)
    res = dict(out_dict)
    print("=== E25: Distributed Training from Scratch (Gloo, world_size=2, Backward + AdamW Parity) ===")
    for k, v in res.items():
        print(f"  {k:28s}: {v:.2e}")
        assert v < 5e-5, f"Parity failed on {k}: {v}"
    out_path = ROOT / "results_e25_distributed_training.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"world_size": 2, "backend": "gloo", **res}, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
