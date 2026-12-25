"""
Mini-Llama Inference Lab — E21b & E22: Native Triton PagedAttention + Static Compact Control
Eliminates BOTH the Python per-request Attention loop AND KV-Gather memory copies from E21!

Implements:
  - GPU-resident Block Table (B, max_blocks) int32 + Sequence Lengths (B,) int32
  - Native Triton PagedAttention Decode Kernel (1 launch per layer for all B requests,
    reads physical blocks directly from k_pool/v_pool via block_tables, native GQA 12Q/4KV,
    Online Softmax in FP32 registers, zero K/V expansion!)
  - Vectorized Batched KV Write (zero Python loop)
  - 4-way controlled comparison on 24 mixed-length requests (max_batch=8):
      S0: Static Padded
      S1: Static Compact (stops finished requests, no mid-batch admission)
      S2: Continuous Batching + Gather SDPA (E21)
      E22: Continuous Batching + Native Triton PagedAttention (ZERO Gather, ZERO Python loop!)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference_engines import load_base_125m, apply_rope
from bench_e21_miniserve import PagedKVCacheManager, Request, prefill_request, step_decode_batch


@triton.jit
def _paged_attn_decode_gqa_kernel(
    Q_ptr, K_pool_ptr, V_pool_ptr, BlockTable_ptr, SeqLens_ptr, Out_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kblk, stride_kh, stride_ks, stride_kd,
    stride_vblk, stride_vh, stride_vs, stride_vd,
    stride_btb, stride_btk,
    stride_ob, stride_oh, stride_od,
    H_Q, H_KV,
    sm_scale,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Native Triton PagedAttention Decode: grid=(B, H_Q), zero KV gather, native GQA."""
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // (H_Q // H_KV)

    seq_len = tl.load(SeqLens_ptr + b)
    num_blks = tl.cdiv(seq_len, BLOCK_SIZE)

    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, BLOCK_SIZE)

    q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32)  # (D,)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for blk_idx in range(0, num_blks):
        phys_blk = tl.load(BlockTable_ptr + b * stride_btb + blk_idx * stride_btk)
        tok_pos = blk_idx * BLOCK_SIZE + offs_s
        s_mask = tok_pos < seq_len

        k_ptrs = K_pool_ptr + phys_blk * stride_kblk + hkv * stride_kh + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd
        v_ptrs = V_pool_ptr + phys_blk * stride_vblk + hkv * stride_vh + offs_s[:, None] * stride_vs + offs_d[None, :] * stride_vd

        k = tl.load(k_ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)  # (BLOCK_SIZE, D)
        v = tl.load(v_ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * sm_scale  # (BLOCK_SIZE,)
        scores = tl.where(s_mask, scores, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.exp(scores - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    out = (acc / l_i).to(tl.float16)
    tl.store(Out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od, out)


def triton_paged_attn_decode(q: torch.Tensor, k_pool_l: torch.Tensor, v_pool_l: torch.Tensor,
                             block_tables: torch.Tensor, seq_lens: torch.Tensor, block_size: int) -> torch.Tensor:
    """q: (B, H_Q, D), k_pool_l/v_pool_l: (num_blocks, H_KV, block_size, D) -> out: (B, H_Q, D)."""
    B, H_Q, D = q.shape
    H_KV = k_pool_l.shape[1]
    out = torch.empty_like(q)
    _paged_attn_decode_gqa_kernel[(B, H_Q)](
        q, k_pool_l, v_pool_l, block_tables, seq_lens, out,
        q.stride(0), q.stride(1), q.stride(2),
        k_pool_l.stride(0), k_pool_l.stride(1), k_pool_l.stride(2), k_pool_l.stride(3),
        v_pool_l.stride(0), v_pool_l.stride(1), v_pool_l.stride(2), v_pool_l.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        H_Q, H_KV,
        1.0 / math.sqrt(D),
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
        num_warps=2,
    )
    return out


@torch.no_grad()
def step_decode_native_paged(model, kv_mgr: PagedKVCacheManager, active: list[Request], device):
    """E22: Fully batched decode step with GPU Block Table + Native Triton PagedAttention (zero Python loop!)."""
    B = len(active)
    toks = torch.tensor([[r.gen_ids[-1]] for r in active], device=device, dtype=torch.long)
    pos_list = [r.seq_len for r in active]
    pos_t = torch.tensor(pos_list, device=device, dtype=torch.long)

    max_blks = 0
    for r in active:
        needed = (r.seq_len + 1 + kv_mgr.block_size - 1) // kv_mgr.block_size
        if needed > len(r.block_table):
            r.block_table.extend(kv_mgr.alloc_blocks(needed - len(r.block_table)))
        if len(r.block_table) > max_blks:
            max_blks = len(r.block_table)

    bt_host = [r.block_table + [0] * (max_blks - len(r.block_table)) for r in active]
    block_tables = torch.tensor(bt_host, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([r.seq_len + 1 for r in active], device=device, dtype=torch.int32)
    write_blks = torch.tensor([r.block_table[r.seq_len // kv_mgr.block_size] for r in active], device=device, dtype=torch.long)
    write_slots = torch.tensor([r.seq_len % kv_mgr.block_size for r in active], device=device, dtype=torch.long)

    x = model.token_embedding(toks)
    cos = model.rope_cos.index_select(0, pos_t).to(device=device, dtype=x.dtype)[:, None, None, :]
    sin = model.rope_sin.index_select(0, pos_t).to(device=device, dtype=x.dtype)[:, None, None, :]

    def rope_hetero(t, c, s):
        te, to = t[..., 0::2], t[..., 1::2]
        return torch.stack((te * c - to * s, te * s + to * c), dim=-1).flatten(-2)

    for layer_idx, blk in enumerate(model.blocks):
        h = blk.norm1(x)
        attn = blk.attn
        q = rope_hetero(attn.q_proj(h).view(B, 1, attn.n_head, attn.head_dim).transpose(1, 2), cos, sin)
        k = rope_hetero(attn.k_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2), cos, sin)
        v = attn.v_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2)

        # Batched vectorized KV write (zero Python loop!)
        kv_mgr.k_pool[layer_idx, write_blks, :, write_slots, :] = k[:, :, 0, :]
        kv_mgr.v_pool[layer_idx, write_blks, :, write_slots, :] = v[:, :, 0, :]

        # Native Triton PagedAttention (1 kernel launch for all B requests, zero KV gather!)
        y = triton_paged_attn_decode(
            q[:, :, 0, :].contiguous(),
            kv_mgr.k_pool[layer_idx],
            kv_mgr.v_pool[layer_idx],
            block_tables,
            seq_lens,
            kv_mgr.block_size,
        )
        x = x + attn.o_proj(y.view(B, 1, -1))
        x = x + blk.ffn(blk.norm2(x))

    nxt = model.lm_head(model.norm_f(x))[:, -1, :].argmax(dim=-1).tolist()
    for r, tok in zip(active, nxt):
        r.seq_len += 1
        r.gen_ids.append(tok)


def run_mode(model, workload_specs, mode: str, max_batch: int = 8):
    device = torch.device("cuda")
    cfg = model.cfg
    kv_mgr = PagedKVCacheManager(cfg.n_layer, cfg.n_kv_head, cfg.n_embd // cfg.n_head, num_blocks=256, block_size=16, device=device, dtype=torch.float16)
    queue = [Request(i, ids, max_tok) for i, (ids, max_tok) in enumerate(workload_specs)]
    finished = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for r in queue:
        r.t_arrival = t0

    step_fn = step_decode_native_paged if mode == "E22_Native_PagedAttn" else step_decode_batch

    if mode == "S0_Static_Padded":
        while queue:
            batch = [queue.pop(0) for _ in range(min(max_batch, len(queue)))]
            for r in batch:
                prefill_request(model, kv_mgr, r, device)
            for _ in range(1, max(r.max_new_tokens for r in batch)):
                step_fn(model, kv_mgr, batch, device)
            t_done = time.perf_counter()
            for r in batch:
                r.t_finish = t_done
                kv_mgr.free(r.block_table)
                finished.append(r)
    elif mode == "S1_Static_Compact":
        while queue:
            active = [queue.pop(0) for _ in range(min(max_batch, len(queue)))]
            for r in active:
                prefill_request(model, kv_mgr, r, device)
            while active:
                step_fn(model, kv_mgr, active, device)
                t_now = time.perf_counter()
                still = []
                for r in active:
                    if len(r.gen_ids) >= r.max_new_tokens:
                        r.t_finish = t_now
                        kv_mgr.free(r.block_table)
                        finished.append(r)
                    else:
                        still.append(r)
                active = still
    else:  # S2_Continuous_Gather or E22_Native_PagedAttn
        active = []
        while queue or active:
            while len(active) < max_batch and queue:
                r = queue.pop(0)
                prefill_request(model, kv_mgr, r, device)
                active.append(r)
            if active:
                step_fn(model, kv_mgr, active, device)
                t_now = time.perf_counter()
                still = []
                for r in active:
                    if len(r.gen_ids) >= r.max_new_tokens:
                        r.t_finish = t_now
                        kv_mgr.free(r.block_table)
                        finished.append(r)
                    else:
                        still.append(r)
                active = still

    torch.cuda.synchronize()
    total_sec = time.perf_counter() - t0
    total_gen = sum(r.max_new_tokens for r in finished)
    ttfts = [(r.t_first_tok - r.t_arrival) * 1000.0 for r in finished]
    e2es = [(r.t_finish - r.t_arrival) * 1000.0 for r in finished]
    return {
        "mode": mode,
        "total_sec": round(total_sec, 3),
        "req_per_sec": round(len(finished) / total_sec, 2),
        "agg_tok_per_sec": round(total_gen / total_sec, 1),
        "ttft_p50_ms": round(float(np.median(ttfts)), 1),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 1),
        "e2e_p50_ms": round(float(np.median(e2es)), 1),
        "peak_kv_blocks": kv_mgr.peak_blocks_used,
        "first_req_gen": sorted(finished, key=lambda x: x.req_id)[0].gen_ids[:16],
    }


def main():
    model = load_base_125m(device="cuda", dtype=torch.float16)
    rng = np.random.default_rng(42)
    workload = []
    for i in range(24):
        plen = int(rng.integers(32, 64))
        gen_len = int(rng.integers(96, 129)) if (i % 4 == 0) else int(rng.integers(16, 25))
        workload.append((rng.integers(10, 20000, size=plen).tolist(), gen_len))

    # Warmup Triton PagedAttention kernel
    run_mode(model, workload[:4], "E22_Native_PagedAttn", max_batch=4)

    modes = ["S0_Static_Padded", "S1_Static_Compact", "S2_Continuous_Gather", "E22_Native_PagedAttn"]
    results = {}
    print("=== E21b & E22: 4-Way Controlled Serving Benchmark (24 mixed requests, max_batch=8) ===")
    print(f"{'Mode':22s} | {'Time(s)':>7s} | {'Req/s':>6s} | {'Tok/s':>7s} | {'TTFT p50/p95':>14s} | {'E2E p50':>9s} | {'PeakKV':>6s}")
    print("-" * 88)
    for m in modes:
        r = run_mode(model, workload, m, max_batch=8)
        results[m] = r
        print(
            f"{m:22s} | {r['total_sec']:6.2f}s | {r['req_per_sec']:6.2f} | {r['agg_tok_per_sec']:7.1f} | "
            f"{r['ttft_p50_ms']:6.1f}/{r['ttft_p95_ms']:6.1f} | {r['e2e_p50_ms']:7.1f}ms | {r['peak_kv_blocks']:3d}blk"
        )

    parity = results["E22_Native_PagedAttn"]["first_req_gen"] == results["S2_Continuous_Gather"]["first_req_gen"]
    print(f"\n[Parity] E22_Native_PagedAttn == S2_Continuous_Gather (first 16 tokens): {parity}")
    out_path = ROOT / "results_e22_paged_attention.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"parity": parity, "results": results}, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
