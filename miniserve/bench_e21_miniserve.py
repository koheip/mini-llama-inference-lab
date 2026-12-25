"""
Mini-Llama Inference Lab — E21: MiniServe (Lightweight LLM Serving Engine from Scratch)
Implements & benchmarks on real Mini-Llama3-125M (RTX 4070 Ti, FP16):
  1. Block-Based Paged KV Cache Manager (block_size=16, dynamic alloc/free, tracks memory utilization)
  2. Static Batching Scheduler (max_batch=8, waits for longest sequence in batch -> head-of-line blocking)
  3. Continuous (Iteration-Level) Batching Scheduler (max_batch=8, admits waiting requests immediately
     when any sequence completes & frees its KV blocks on the spot!)

Evaluates a realistic mixed-length 24-request concurrent workload (short 16-24 tok + long 96-128 tok)
and measures: Requests/sec, Aggregate Decode tok/s, TTFT p50/p95, Total Makespan, and KV Block Utilization.
"""
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference_engines import load_base_125m, apply_rope


class PagedKVCacheManager:
    """Manages fixed-size physical KV blocks (block_size=16) shared across all active requests."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, num_blocks: int, block_size: int, device, dtype):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.free_blocks = list(range(num_blocks))
        self.k_pool = torch.zeros((n_layers, num_blocks, n_kv_heads, block_size, head_dim), device=device, dtype=dtype)
        self.v_pool = torch.zeros((n_layers, num_blocks, n_kv_heads, block_size, head_dim), device=device, dtype=dtype)
        self.peak_blocks_used = 0

    def alloc_blocks(self, n: int) -> list[int]:
        assert len(self.free_blocks) >= n, "Out of KV blocks!"
        blocks = [self.free_blocks.pop() for _ in range(n)]
        used = self.num_blocks - len(self.free_blocks)
        if used > self.peak_blocks_used:
            self.peak_blocks_used = used
        return blocks

    def free(self, blocks: list[int]):
        self.free_blocks.extend(blocks)

    def write_token(self, layer_idx: int, block_id: int, slot: int, k: torch.Tensor, v: torch.Tensor):
        self.k_pool[layer_idx, block_id, :, slot, :] = k
        self.v_pool[layer_idx, block_id, :, slot, :] = v

    def gather_kv(self, layer_idx: int, block_table: list[int], seq_len: int):
        # Gather active blocks into contiguous (n_kv_heads, seq_len, head_dim)
        idx = torch.tensor(block_table, device=self.k_pool.device, dtype=torch.long)
        k = self.k_pool[layer_idx, idx].permute(1, 0, 2, 3).reshape(self.k_pool.shape[2], -1, self.k_pool.shape[4])[:, :seq_len, :]
        v = self.v_pool[layer_idx, idx].permute(1, 0, 2, 3).reshape(self.v_pool.shape[2], -1, self.v_pool.shape[4])[:, :seq_len, :]
        return k, v


@dataclass
class Request:
    req_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    gen_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    seq_len: int = 0
    prefilled: bool = False
    t_arrival: float = 0.0
    t_first_tok: float = 0.0
    t_finish: float = 0.0


@torch.no_grad()
def step_decode_batch(model, kv_mgr: PagedKVCacheManager, active: list[Request], device):
    """Runs 1 batched forward step for all active requests (last-token-only LM Head + Paged KV!)."""
    B = len(active)
    toks = torch.tensor([[r.gen_ids[-1]] for r in active], device=device, dtype=torch.long)
    pos_list = [r.seq_len for r in active]
    pos_t = torch.tensor(pos_list, device=device, dtype=torch.long)

    # Ensure every request has a physical KV block for its new slot
    for r in active:
        needed = (r.seq_len + 1 + kv_mgr.block_size - 1) // kv_mgr.block_size
        if needed > len(r.block_table):
            r.block_table.extend(kv_mgr.alloc_blocks(needed - len(r.block_table)))

    x = model.token_embedding(toks)  # (B, 1, C)
    cos = model.rope_cos.index_select(0, pos_t).to(device=device, dtype=x.dtype)[:, None, None, :]  # (B, 1, 1, D/2)
    sin = model.rope_sin.index_select(0, pos_t).to(device=device, dtype=x.dtype)[:, None, None, :]

    def rope_hetero(t, c, s):
        te, to = t[..., 0::2], t[..., 1::2]
        return torch.stack((te * c - to * s, te * s + to * c), dim=-1).flatten(-2)

    for layer_idx, blk in enumerate(model.blocks):
        h = blk.norm1(x)
        attn = blk.attn
        q = attn.q_proj(h).view(B, 1, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(B, 1, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        q = rope_hetero(q, cos, sin)
        k = rope_hetero(k, cos, sin)

        ys = []
        for i, r in enumerate(active):
            blk_id = r.block_table[r.seq_len // kv_mgr.block_size]
            slot = r.seq_len % kv_mgr.block_size
            kv_mgr.write_token(layer_idx, blk_id, slot, k[i, :, 0, :], v[i, :, 0, :])
            kf, vf = kv_mgr.gather_kv(layer_idx, r.block_table, r.seq_len + 1)
            if attn.n_rep > 1:
                kf = kf.unsqueeze(1).expand(attn.n_kv_head, attn.n_rep, r.seq_len + 1, attn.head_dim).reshape(attn.n_head, r.seq_len + 1, attn.head_dim)
                vf = vf.unsqueeze(1).expand(attn.n_kv_head, attn.n_rep, r.seq_len + 1, attn.head_dim).reshape(attn.n_head, r.seq_len + 1, attn.head_dim)
            yi = F.scaled_dot_product_attention(q[i : i + 1], kf.unsqueeze(0), vf.unsqueeze(0), is_causal=False)
            ys.append(yi)
        y = torch.cat(ys, dim=0).transpose(1, 2).contiguous().view(B, 1, -1)
        x = x + attn.o_proj(y)
        x = x + blk.ffn(blk.norm2(x))

    nxt = model.lm_head(model.norm_f(x))[:, -1, :].argmax(dim=-1).tolist()
    for r, tok in zip(active, nxt):
        r.seq_len += 1
        r.gen_ids.append(tok)


@torch.no_grad()
def prefill_request(model, kv_mgr: PagedKVCacheManager, r: Request, device):
    T0 = len(r.prompt_ids)
    needed = (T0 + kv_mgr.block_size - 1) // kv_mgr.block_size
    r.block_table.extend(kv_mgr.alloc_blocks(needed))
    p = torch.tensor([r.prompt_ids], device=device, dtype=torch.long)
    x = model.token_embedding(p)
    cos = model.rope_cos[:T0].to(device=device, dtype=x.dtype)
    sin = model.rope_sin[:T0].to(device=device, dtype=x.dtype)

    for layer_idx, blk in enumerate(model.blocks):
        h = blk.norm1(x)
        attn = blk.attn
        q = attn.q_proj(h).view(1, T0, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(1, T0, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(1, T0, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        for pos in range(T0):
            kv_mgr.write_token(layer_idx, r.block_table[pos // kv_mgr.block_size], pos % kv_mgr.block_size, k[0, :, pos, :], v[0, :, pos, :])
        if attn.n_rep > 1:
            k = k.unsqueeze(2).expand(1, attn.n_kv_head, attn.n_rep, T0, attn.head_dim).reshape(1, attn.n_head, T0, attn.head_dim)
            v = v.unsqueeze(2).expand(1, attn.n_kv_head, attn.n_rep, T0, attn.head_dim).reshape(1, attn.n_head, T0, attn.head_dim)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T0 > 1)).transpose(1, 2).contiguous().view(1, T0, -1)
        x = x + attn.o_proj(y)
        x = x + blk.ffn(blk.norm2(x))

    nxt = int(model.lm_head(model.norm_f(x[:, -1:, :]))[0, 0].argmax().item())
    r.seq_len = T0
    r.gen_ids.append(nxt)
    r.prefilled = True
    r.t_first_tok = time.perf_counter()


def run_serving_benchmark(model, workload_specs, mode: str, max_batch: int = 8):
    device = torch.device("cuda")
    cfg = model.cfg
    kv_mgr = PagedKVCacheManager(cfg.n_layer, cfg.n_kv_head, cfg.n_embd // cfg.n_head, num_blocks=256, block_size=16, device=device, dtype=torch.float16)

    queue = [Request(i, ids, max_tok) for i, (ids, max_tok) in enumerate(workload_specs)]
    finished = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for r in queue:
        r.t_arrival = t0

    if mode == "static_batching":
        while queue:
            batch = [queue.pop(0) for _ in range(min(max_batch, len(queue)))]
            for r in batch:
                prefill_request(model, kv_mgr, r, device)
            # Static batching: ALL requests in batch stay locked until longest finishes!
            max_steps = max(r.max_new_tokens for r in batch)
            for _ in range(1, max_steps):
                step_decode_batch(model, kv_mgr, batch, device)
            t_done = time.perf_counter()
            for r in batch:
                r.t_finish = t_done
                kv_mgr.free(r.block_table)
                finished.append(r)
    elif mode == "continuous_batching":
        active = []
        while queue or active:
            while len(active) < max_batch and queue:
                r = queue.pop(0)
                prefill_request(model, kv_mgr, r, device)
                active.append(r)
            if active:
                step_decode_batch(model, kv_mgr, active, device)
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
    total_gen_toks = sum(r.max_new_tokens for r in finished)
    ttfts = [(r.t_first_tok - r.t_arrival) * 1000.0 for r in finished]
    e2es = [(r.t_finish - r.t_arrival) * 1000.0 for r in finished]
    peak_kv_mib = kv_mgr.peak_blocks_used * kv_mgr.block_size * 2 * cfg.n_layer * cfg.n_kv_head * (cfg.n_embd // cfg.n_head) * 2 / (1024 ** 2)
    return {
        "mode": mode,
        "requests": len(finished),
        "total_sec": round(total_sec, 3),
        "req_per_sec": round(len(finished) / total_sec, 2),
        "agg_tok_per_sec": round(total_gen_toks / total_sec, 1),
        "ttft_p50_ms": round(float(np.median(ttfts)), 1),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 1),
        "e2e_p50_ms": round(float(np.median(e2es)), 1),
        "peak_kv_blocks": kv_mgr.peak_blocks_used,
        "peak_kv_mib": round(peak_kv_mib, 2),
    }


def main():
    device = torch.device("cuda")
    model = load_base_125m(device="cuda", dtype=torch.float16)

    # Realistic mixed-length workload: 24 requests (18 short 16-24 tok, 6 long 96-128 tok)
    rng = np.random.default_rng(42)
    workload = []
    for i in range(24):
        plen = int(rng.integers(32, 64))
        gen_len = int(rng.integers(96, 129)) if (i % 4 == 0) else int(rng.integers(16, 25))
        workload.append((rng.integers(10, 20000, size=plen).tolist(), gen_len))

    # Warmup
    run_serving_benchmark(model, workload[:4], "continuous_batching", max_batch=4)

    res_static = run_serving_benchmark(model, workload, "static_batching", max_batch=8)
    res_cont = run_serving_benchmark(model, workload, "continuous_batching", max_batch=8)

    print("=== E21: MiniServe Concurrent Serving Benchmark (24 mixed-length requests, max_batch=8) ===")
    for r in (res_static, res_cont):
        print(
            f"  {r['mode']:20s} | {r['total_sec']:5.2f}s | {r['req_per_sec']:5.2f} req/s | "
            f"{r['agg_tok_per_sec']:6.1f} tok/s | TTFT p50/p95={r['ttft_p50_ms']:5.1f}/{r['ttft_p95_ms']:5.1f}ms | "
            f"E2E p50={r['e2e_p50_ms']:6.1f}ms | PeakKV={r['peak_kv_blocks']} blks ({r['peak_kv_mib']} MiB)"
        )
    sp = round(res_cont["agg_tok_per_sec"] / res_static["agg_tok_per_sec"], 2)
    print(f"\n  => Continuous Batching + Paged KV Speedup vs. Static Batching: {sp}x throughput, "
          f"E2E p50 latency {res_static['e2e_p50_ms']:.0f}ms -> {res_cont['e2e_p50_ms']:.0f}ms!")

    out_path = ROOT / "results_e21_miniserve.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"static_batching": res_static, "continuous_batching": res_cont, "throughput_speedup": sp}, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
