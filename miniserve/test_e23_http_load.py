"""
Mini-Llama Inference Lab — E23 Concurrent HTTP Load Test
Starts server_miniserve.py on 127.0.0.1:8091, fires 12 concurrent mixed-length Japanese HTTP requests
to /v1/completions, verifies valid responses & /metrics, and shuts down cleanly.
"""
import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = Path(__file__).resolve().parent / "server_miniserve.py"
BASE_URL = "http://127.0.0.1:8091"

PROMPTS = [
    ("人工知能の発展によって、", 24),
    ("日本の四季の中で、春には", 64),
    ("機械学習における過学習とは、", 24),
    ("物理シミュレータと実世界の差は", 64),
    ("GPUの並列計算を活用すると、", 24),
    ("自然言語処理の分野では、", 24),
    ("東京は日本の首都であり、", 24),
    ("強化学習とは、エージェントが", 64),
    ("プログラミング言語Pythonは、", 24),
    ("深層学習の推論高速化では、", 24),
    ("統計学における仮説検定では、", 24),
    ("未来のロボットは、人間と", 64),
]


def post_completion(prompt: str, max_tokens: int):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(f"{BASE_URL}/v1/completions", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    proc = subprocess.Popen([sys.executable, str(SERVER_SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # Wait for /health
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("MiniServe failed to start!")

        # Warmup 1 request (compiles Triton PagedAttention kernel)
        post_completion("こんにちは、", 16)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(post_completion, p, mt) for p, mt in PROMPTS]
            outs = [f.result() for f in futs]
        total_sec = time.perf_counter() - t0

        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5) as r:
            srv_metrics = json.loads(r.read().decode("utf-8"))

        ttfts = [o["metrics"]["ttft_ms"] for o in outs]
        e2es = [o["metrics"]["e2e_ms"] for o in outs]
        total_toks = sum(o["usage"]["completion_tokens"] for o in outs)

        summary = {
            "concurrent_requests": len(PROMPTS),
            "total_sec": round(total_sec, 3),
            "http_req_per_sec": round(len(PROMPTS) / total_sec, 2),
            "http_agg_tok_per_sec": round(total_toks / total_sec, 1),
            "ttft_p50_ms": round(float(np.median(ttfts)), 1),
            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 1),
            "e2e_p50_ms": round(float(np.median(e2es)), 1),
            "server_metrics": srv_metrics,
            "sample_output": outs[0]["choices"][0]["text"][:60],
        }
        print("=== E23: MiniServe Live OpenAI-Compatible FastAPI HTTP Load Test (12 concurrent requests) ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        out_path = ROOT / "results_e23_http_load.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Saved -> {out_path}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
