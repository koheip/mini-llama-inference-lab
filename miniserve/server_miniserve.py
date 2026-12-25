"""
Mini-Llama Inference Lab — E23: MiniServe OpenAI-Compatible FastAPI Server
Connects our real Mini-Llama3-125M + Continuous Batching Scheduler + Native Triton PagedAttention
to a live async HTTP server (/v1/completions, /health, /metrics).
"""
import asyncio
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference_engines import load_base_125m
from bench_e21_miniserve import PagedKVCacheManager, Request, prefill_request
from bench_e22_paged_attention import step_decode_native_paged

TOK_PATH = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm\runs_125m_logs\tokenizer_ja_32k.json")


class CompletionReq(BaseModel):
    prompt: str
    max_tokens: int = 32


class AsyncMiniServeEngine:
    """Background continuous-batching engine thread serving concurrent FastAPI requests."""

    def __init__(self, max_batch: int = 8):
        self.device = torch.device("cuda")
        self.model = load_base_125m(device="cuda", dtype=torch.float16)
        self.tok = Tokenizer.from_file(str(TOK_PATH))
        cfg = self.model.cfg
        self.kv_mgr = PagedKVCacheManager(
            cfg.n_layer, cfg.n_kv_head, cfg.n_embd // cfg.n_head,
            num_blocks=256, block_size=16, device=self.device, dtype=torch.float16,
        )
        self.max_batch = max_batch
        self.lock = threading.Lock()
        self.pending: list[tuple[Request, asyncio.AbstractEventLoop, asyncio.Future]] = []
        self.active: list[tuple[Request, asyncio.AbstractEventLoop, asyncio.Future]] = []
        self.req_counter = 0
        self.total_completed = 0
        self.total_tokens_gen = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, prompt: str, max_tokens: int, loop: asyncio.AbstractEventLoop) -> asyncio.Future:
        fut = loop.create_future()
        ids = self.tok.encode(prompt).ids[:256]
        if not ids:
            ids = [1]
        with self.lock:
            self.req_counter += 1
            req = Request(self.req_counter, ids, max(1, min(max_tokens, 128)))
            req.t_arrival = time.perf_counter()
            self.pending.append((req, loop, fut))
        return fut

    def _loop(self):
        while self.running:
            with self.lock:
                while len(self.active) < self.max_batch and self.pending:
                    item = self.pending.pop(0)
                    prefill_request(self.model, self.kv_mgr, item[0], self.device)
                    self.active.append(item)
            if not self.active:
                time.sleep(0.002)
                continue

            reqs = [a[0] for a in self.active]
            step_decode_native_paged(self.model, self.kv_mgr, reqs, self.device)
            t_now = time.perf_counter()

            still = []
            for req, loop, fut in self.active:
                if len(req.gen_ids) >= req.max_new_tokens:
                    req.t_finish = t_now
                    self.kv_mgr.free(req.block_table)
                    text = self.tok.decode(req.gen_ids)
                    self.total_completed += 1
                    self.total_tokens_gen += len(req.gen_ids)
                    res = {
                        "id": f"cmpl-{req.req_id}",
                        "object": "text_completion",
                        "model": "mini-llama3-125m-ja",
                        "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": len(req.prompt_ids), "completion_tokens": len(req.gen_ids)},
                        "metrics": {
                            "ttft_ms": round((req.t_first_tok - req.t_arrival) * 1000.0, 1),
                            "e2e_ms": round((req.t_finish - req.t_arrival) * 1000.0, 1),
                        },
                    }
                    loop.call_soon_threadsafe(fut.set_result, res)
                else:
                    still.append((req, loop, fut))
            self.active = still


app = FastAPI(title="MiniServe (E23) — Continuous Batching + Native Triton PagedAttention")
engine: Optional[AsyncMiniServeEngine] = None


@app.on_event("startup")
def _startup():
    global engine
    engine = AsyncMiniServeEngine(max_batch=8)


@app.get("/health")
def health():
    return {"status": "ok", "model": "mini-llama3-125m-ja", "backend": "continuous_batching+triton_paged_attn"}


@app.get("/metrics")
def metrics():
    return {
        "total_completed": engine.total_completed,
        "total_tokens_gen": engine.total_tokens_gen,
        "peak_kv_blocks": engine.kv_mgr.peak_blocks_used,
        "free_kv_blocks": len(engine.kv_mgr.free_blocks),
    }


@app.post("/v1/completions")
async def completions(req: CompletionReq):
    loop = asyncio.get_running_loop()
    return await engine.submit(req.prompt, req.max_tokens, loop)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8091, log_level="warning")
