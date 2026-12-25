"""
Mini-Llama Inference Lab — E24: Distributed Inference & Training Fundamentals (Gloo, 2 Processes, $0)
Implements and verifies exact numerical parity (< 1e-5) for:
  1. Megatron-LM Style Tensor Parallelism (TP=2):
     - Column-Parallel Linear (Gate/Up projections split along output dim -> local SwiGLU)
     - Row-Parallel Linear (Down projection split along input dim -> dist.all_reduce(SUM))
  2. 2-Stage Pipeline Parallelism (PP=2):
     - Stage 0 (Rank 0) runs Layers 0..7 -> dist.send(activations, dst=1)
     - Stage 1 (Rank 1) dist.recv(activations, src=0) -> runs Layers 8..15
"""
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
    def __init__(self, d_model: int = 768, d_ff: int = 2048):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def worker_tp_and_pp(rank: int, world_size: int, out_dict):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29511"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # ---------------- Part 1: Megatron-LM Tensor Parallelism (TP=2) ----------------
    torch.manual_seed(42)
    d_model, d_ff = 768, 2048
    ref_mlp = SwiGLUMLP(d_model, d_ff).eval()
    x = torch.randn(4, 16, d_model)

    with torch.no_grad():
        y_ref = ref_mlp(x)

        # Shard weights across 2 ranks:
        # Column-parallel: split output dim [d_ff // 2]
        # Row-parallel:    split input dim  [d_ff // 2]
        half_ff = d_ff // world_size
        lo, hi = rank * half_ff, (rank + 1) * half_ff
        w_gate_shard = ref_mlp.w_gate.weight[lo:hi, :]   # (1024, 768)
        w_up_shard = ref_mlp.w_up.weight[lo:hi, :]       # (1024, 768)
        w_down_shard = ref_mlp.w_down.weight[:, lo:hi]   # (768, 1024)

        h_local = F.silu(F.linear(x, w_gate_shard)) * F.linear(x, w_up_shard)
        y_partial = F.linear(h_local, w_down_shard)
        dist.all_reduce(y_partial, op=dist.ReduceOp.SUM)
        tp_max_err = (y_partial - y_ref).abs().max().item()

    # ---------------- Part 2: 2-Stage Pipeline Parallelism (PP=2) ----------------
    torch.manual_seed(123)
    layers = nn.ModuleList([nn.Sequential(nn.LayerNorm(d_model), SwiGLUMLP(d_model, d_ff)) for _ in range(4)]).eval()
    x_pp = torch.randn(4, 16, d_model)

    with torch.no_grad():
        h_ref = x_pp.clone()
        for lyr in layers:
            h_ref = h_ref + lyr(h_ref)

        if rank == 0:
            h = x_pp.clone()
            for lyr in layers[:2]:
                h = h + lyr(h)
            dist.send(h.contiguous(), dst=1)
        else:
            h = torch.empty_like(x_pp)
            dist.recv(h, src=0)
            for lyr in layers[2:]:
                h = h + lyr(h)
            pp_max_err = (h - h_ref).abs().max().item()
            out_dict["tp_max_abs_err"] = round(tp_max_err, 8)
            out_dict["pp_max_abs_err"] = round(pp_max_err, 8)

    dist.destroy_process_group()


def main():
    mgr = mp.Manager()
    out_dict = mgr.dict()
    mp.spawn(worker_tp_and_pp, args=(2, out_dict), nprocs=2, join=True)
    res = dict(out_dict)
    print("=== E24: Distributed Tensor Parallelism (TP=2) & Pipeline Parallelism (PP=2) via Gloo ===")
    print(f"  Megatron-LM TP=2 (Column+Row Parallel + AllReduce) max_abs_err = {res['tp_max_abs_err']:.2e}")
    print(f"  2-Stage PP=2 (Stage 0 -> dist.send/recv -> Stage 1) max_abs_err = {res['pp_max_abs_err']:.2e}")
    assert res["tp_max_abs_err"] < 1e-5 and res["pp_max_abs_err"] < 1e-5
    out_path = ROOT / "results_e24_distributed.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"world_size": 2, "backend": "gloo", **res}, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
