"""
Mini-Llama Inference Lab — E23 v2: MiniServe Production-Grade OpenAI-Compatible Server
Powered by Mini-Llama3-125M + Continuous Batching + Native Triton PagedAttention.

Features:
  - /v1/completions & /v1/chat/completions (OpenAI-compatible schemas)
  - stream=True (Server-Sent Events token-by-token streaming)
  - temperature, top_p (nucleus sampling), and stop sequences
  - Queue limit & backpressure (HTTP 429 Too Many Requests)
  - Client disconnect / cancellation with immediate KV block reclamation
  - Prometheus text-format /metrics endpoint
"""
import asyncio
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request as FastAPIRequest
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os
from inference_engines import load_base_125m, apply_rope
from bench_e21_miniserve import PagedKVCacheManager, Request as BaseRequest
from bench_e22_paged_attention import triton_paged_attn_decode

TOK_PATH = Path(os.environ.get(
    "MINISERVE_TOK_PATH",
    r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm\runs_125m_logs\tokenizer_ja_32k.json",
))


class ChatMessage(BaseModel):
    role: str
    content: str


class CompletionReq(BaseModel):
    model: str = "mini-llama3-125m-ja"
    prompt: str
    max_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 0.95
    stop: Optional[list[str]] = None
    stream: bool = False


class ChatCompletionReq(BaseModel):
    model: str = "mini-llama3-125m-ja"
    messages: list[ChatMessage]
    max_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 0.95
    stop: Optional[list[str]] = None
    stream: bool = False


@dataclass
class ServeJob:
    req: BaseRequest
    temperature: float
    top_p: float
    stop: list[str]
    loop: asyncio.AbstractEventLoop
    token_queue: asyncio.Queue
    cancelled: bool = False
    generated_text: str = ""


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 1e-5:
        return int(logits.argmax(dim=-1).item())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum_probs - sorted_probs) > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum().clamp(min=1e-8)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def prefill_with_sampling(model, kv_mgr: PagedKVCacheManager, job: ServeJob, device) -> int:
    """Prefill using last-token-only LM head + per-request temperature/top_p sampling on token 1!"""
    r = job.req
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
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=(T0 > 1)).transpose(1, 2).contiguous().view(1, T0, -1)
        x = x + attn.o_proj(y)
        x = x + blk.ffn(blk.norm2(x))
    logits = model.lm_head(model.norm_f(x[:, -1:, :]))[0, 0]
    nxt = sample_next_token(logits, job.temperature, job.top_p)
    r.seq_len = T0
    r.gen_ids.append(nxt)
    r.prefilled = True
    r.t_first_tok = time.perf_counter()
    return nxt


def _check_and_strip_stop(text: str, stops: list[str]) -> tuple[bool, str]:
    for s in stops:
        if s and s in text:
            return True, text.split(s, 1)[0]
    return False, text


@torch.no_grad()
def step_decode_v2(model, kv_mgr: PagedKVCacheManager, jobs: list[ServeJob], device) -> list[int]:
    """Batched decode with Native Triton PagedAttention + per-request temperature/top_p sampling."""
    active = [j.req for j in jobs]
    B = len(active)
    toks = torch.tensor([[r.gen_ids[-1]] for r in active], device=device, dtype=torch.long)
    pos_t = torch.tensor([r.seq_len for r in active], device=device, dtype=torch.long)

    max_blks = 0
    for r in active:
        needed = (r.seq_len + 1 + kv_mgr.block_size - 1) // kv_mgr.block_size
        if needed > len(r.block_table):
            r.block_table.extend(kv_mgr.alloc_blocks(needed - len(r.block_table)))
        max_blks = max(max_blks, len(r.block_table))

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

        kv_mgr.k_pool[layer_idx, write_blks, :, write_slots, :] = k[:, :, 0, :]
        kv_mgr.v_pool[layer_idx, write_blks, :, write_slots, :] = v[:, :, 0, :]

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

    logits = model.lm_head(model.norm_f(x))[:, -1, :]  # (B, V)
    next_toks = []
    for i, job in enumerate(jobs):
        tok = sample_next_token(logits[i], job.temperature, job.top_p)
        job.req.seq_len += 1
        job.req.gen_ids.append(tok)
        next_toks.append(tok)
    return next_toks


class MiniServeV2Engine:
    def __init__(self, max_batch: int = 8, max_queue: int = 16):
        self.device = torch.device("cuda")
        self.model = load_base_125m(device="cuda", dtype=torch.float16)
        self.tok = Tokenizer.from_file(str(TOK_PATH))
        cfg = self.model.cfg
        self.kv_mgr = PagedKVCacheManager(
            cfg.n_layer, cfg.n_kv_head, cfg.n_embd // cfg.n_head,
            num_blocks=256, block_size=16, device=self.device, dtype=torch.float16,
        )
        self.max_batch = max_batch
        self.max_queue = max_queue
        self.lock = threading.Lock()
        self.pending: list[ServeJob] = []
        self.active: list[ServeJob] = []
        self.req_counter = 0
        self.total_completed = 0
        self.total_cancelled = 0
        self.total_rejected_429 = 0
        self.total_tokens_gen = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, prompt: str, max_tokens: int, temperature: float, top_p: float,
               stop: Optional[list[str]], loop: asyncio.AbstractEventLoop) -> ServeJob:
        with self.lock:
            if len(self.pending) >= self.max_queue:
                self.total_rejected_429 += 1
                raise HTTPException(status_code=429, detail="MiniServe queue full (backpressure)")
            ids = self.tok.encode(prompt).ids[:256] or [1]
            self.req_counter += 1
            req = BaseRequest(self.req_counter, ids, max(1, min(max_tokens, 128)))
            req.t_arrival = time.perf_counter()
            job = ServeJob(
                req=req,
                temperature=temperature,
                top_p=top_p,
                stop=stop or [],
                loop=loop,
                token_queue=asyncio.Queue(),
            )
            self.pending.append(job)
            return job

    def _emit(self, job: ServeJob, payload: dict):
        job.loop.call_soon_threadsafe(job.token_queue.put_nowait, payload)

    def _finish_job(self, job: ServeJob, reason: str):
        self.kv_mgr.free(job.req.block_table)
        job.req.block_table = []
        if reason == "cancelled":
            self.total_cancelled += 1
        else:
            self.total_completed += 1
            self.total_tokens_gen += len(job.req.gen_ids)
        self._emit(job, {"done": True, "finish_reason": reason, "usage": {
            "prompt_tokens": len(job.req.prompt_ids),
            "completion_tokens": len(job.req.gen_ids),
        }})

    def _loop(self):
        while self.running:
            with self.lock:
                # Drop cancelled pending jobs immediately
                self.pending = [j for j in self.pending if not j.cancelled]
                while len(self.active) < self.max_batch and self.pending:
                    job = self.pending.pop(0)
                    prefill_with_sampling(self.model, self.kv_mgr, job, self.device)
                    first_piece = self.tok.decode([job.req.gen_ids[-1]])
                    job.generated_text += first_piece
                    hit_stop, clean = _check_and_strip_stop(job.generated_text, job.stop)
                    if hit_stop:
                        if clean:
                            self._emit(job, {"done": False, "delta": clean})
                        self._finish_job(job, "stop")
                    else:
                        self._emit(job, {"done": False, "delta": first_piece})
                        if len(job.req.gen_ids) >= job.req.max_new_tokens:
                            self._finish_job(job, "length")
                        else:
                            self.active.append(job)

            if not self.active:
                time.sleep(0.002)
                continue

            # Reclaim cancelled active jobs before decode step
            running_jobs = []
            for job in self.active:
                if job.cancelled:
                    self._finish_job(job, "cancelled")
                else:
                    running_jobs.append(job)
            self.active = running_jobs
            if not self.active:
                continue

            next_toks = step_decode_v2(self.model, self.kv_mgr, self.active, self.device)
            still = []
            for job, tok in zip(self.active, next_toks):
                piece = self.tok.decode([tok])
                prev_len = len(job.generated_text)
                job.generated_text += piece
                hit_stop, clean = _check_and_strip_stop(job.generated_text, job.stop)
                if hit_stop:
                    rem = clean[prev_len:]
                    if rem:
                        self._emit(job, {"done": False, "delta": rem})
                    self._finish_job(job, "stop")
                else:
                    self._emit(job, {"done": False, "delta": piece})
                    if len(job.req.gen_ids) >= job.req.max_new_tokens:
                        self._finish_job(job, "length")
                    else:
                        still.append(job)
            self.active = still


app = FastAPI(title="MiniServe v2 — OpenAI-Compatible Continuous Batching + Native Triton PagedAttention")
engine: Optional[MiniServeV2Engine] = None


@app.on_event("startup")
def _startup():
    global engine
    engine = MiniServeV2Engine(max_batch=8, max_queue=16)


@app.get("/health")
def health():
    return {"status": "ok", "version": "v2", "model": "mini-llama3-125m-ja"}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    lines = [
        f"miniserve_requests_completed_total {engine.total_completed}",
        f"miniserve_requests_cancelled_total {engine.total_cancelled}",
        f"miniserve_requests_rejected_429_total {engine.total_rejected_429}",
        f"miniserve_tokens_generated_total {engine.total_tokens_gen}",
        f"miniserve_kv_blocks_peak {engine.kv_mgr.peak_blocks_used}",
        f"miniserve_kv_blocks_free {len(engine.kv_mgr.free_blocks)}",
        f"miniserve_queue_depth {len(engine.pending)}",
    ]
    return "\n".join(lines) + "\n"


def format_chat_prompt(messages: list[ChatMessage]) -> str:
    parts = []
    for m in messages:
        role = "ユーザー" if m.role == "user" else ("アシスタント" if m.role == "assistant" else "システム")
        parts.append(f"### {role}:\n{m.content}")
    parts.append("### アシスタント:\n")
    return "\n".join(parts)


async def _collect_or_stream(job: ServeJob, http_req: FastAPIRequest, stream: bool, is_chat: bool):
    if stream:
        async def gen():
            try:
                while True:
                    if await http_req.is_disconnected():
                        job.cancelled = True
                        break
                    item = await job.token_queue.get()
                    if item["done"]:
                        yield "data: [DONE]\n\n"
                        break
                    if is_chat:
                        chunk = {"id": f"chatcmpl-{job.req.req_id}", "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "delta": {"content": item["delta"]}, "finish_reason": None}]}
                    else:
                        chunk = {"id": f"cmpl-{job.req.req_id}", "object": "text_completion",
                                 "choices": [{"index": 0, "text": item["delta"], "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            except asyncio.CancelledError:
                job.cancelled = True
                raise
        return StreamingResponse(gen(), media_type="text/event-stream")

    pieces = []
    finish_reason = "length"
    usage = {}
    while True:
        item = await job.token_queue.get()
        if item["done"]:
            finish_reason = item["finish_reason"]
            usage = item["usage"]
            break
        pieces.append(item["delta"])
    full_text = "".join(pieces)
    if is_chat:
        return {
            "id": f"chatcmpl-{job.req.req_id}",
            "object": "chat.completion",
            "model": "mini-llama3-125m-ja",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": finish_reason}],
            "usage": usage,
        }
    return {
        "id": f"cmpl-{job.req.req_id}",
        "object": "text_completion",
        "model": "mini-llama3-125m-ja",
        "choices": [{"index": 0, "text": full_text, "finish_reason": finish_reason}],
        "usage": usage,
    }


@app.post("/v1/completions")
async def completions(req: CompletionReq, http_req: FastAPIRequest):
    job = engine.submit(req.prompt, req.max_tokens, req.temperature, req.top_p, req.stop, asyncio.get_running_loop())
    return await _collect_or_stream(job, http_req, req.stream, is_chat=False)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionReq, http_req: FastAPIRequest):
    prompt = format_chat_prompt(req.messages)
    job = engine.submit(prompt, req.max_tokens, req.temperature, req.top_p, req.stop, asyncio.get_running_loop())
    return await _collect_or_stream(job, http_req, req.stream, is_chat=True)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8091, log_level="warning")
