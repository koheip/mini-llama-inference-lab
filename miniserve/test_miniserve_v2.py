"""Automated pytest suite for MiniServe v2 (OpenAI Chat/Completions, SSE Streaming, Sampling, Stop, Prometheus)."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

SERVER_SCRIPT = Path(__file__).resolve().parent / "server_miniserve.py"
BASE_URL = "http://127.0.0.1:8091"


@pytest.fixture(scope="module")
def miniserve_server():
    proc = subprocess.Popen([sys.executable, str(SERVER_SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        proc.terminate()
        raise RuntimeError("MiniServe v2 failed to start")
    yield BASE_URL
    proc.terminate()
    proc.wait(timeout=5)


def _post_json(url: str, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def test_health(miniserve_server):
    with urllib.request.urlopen(f"{miniserve_server}/health", timeout=5) as r:
        data = json.loads(r.read().decode("utf-8"))
    assert data["status"] == "ok" and data["version"] == "v2"


def test_completions_greedy_and_sampling(miniserve_server):
    r_greedy = _post_json(f"{miniserve_server}/v1/completions", {"prompt": "人工知能とは、", "max_tokens": 12, "temperature": 0.0})
    assert r_greedy["object"] == "text_completion"
    assert r_greedy["usage"]["completion_tokens"] == 12

    r_samp = _post_json(f"{miniserve_server}/v1/completions", {"prompt": "日本の春は", "max_tokens": 12, "temperature": 0.8, "top_p": 0.9})
    assert r_samp["usage"]["completion_tokens"] == 12


def test_stop_sequence(miniserve_server):
    # Force a guaranteed stop sequence by stopping on the first generated character of a greedy run
    base = _post_json(f"{miniserve_server}/v1/completions", {"prompt": "人工知能とは、", "max_tokens": 16, "temperature": 0.0})
    txt = base["choices"][0]["text"]
    stop_tok = txt[2:4] if len(txt) >= 4 else txt[:1]
    r = _post_json(f"{miniserve_server}/v1/completions", {"prompt": "人工知能とは、", "max_tokens": 16, "temperature": 0.0, "stop": [stop_tok]})
    assert r["choices"][0]["finish_reason"] == "stop"
    assert stop_tok not in r["choices"][0]["text"]


def test_max_tokens_1_sampling(miniserve_server):
    # Verify 1st token is genuinely stochastic at high temperature (not hardcoded greedy)
    outputs = {
        _post_json(f"{miniserve_server}/v1/completions", {"prompt": "未来のAIは", "max_tokens": 1, "temperature": 2.0, "top_p": 0.99})["choices"][0]["text"]
        for _ in range(8)
    }
    assert len(outputs) >= 2, f"Expected stochastic 1st-token sampling, got identical outputs: {outputs}"


def test_chat_completions(miniserve_server):
    r = _post_json(
        f"{miniserve_server}/v1/chat/completions",
        {"messages": [{"role": "user", "content": "こんにちは"}], "max_tokens": 12, "temperature": 0.0},
    )
    assert r["object"] == "chat.completion"
    assert r["choices"][0]["message"]["role"] == "assistant"
    assert len(r["choices"][0]["message"]["content"]) > 0


def test_sse_streaming(miniserve_server):
    req = urllib.request.Request(
        f"{miniserve_server}/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": "AIについて教えて"}], "max_tokens": 10, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=30) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8").strip()
            if line == "data: [DONE]":
                saw_done = True
            elif line.startswith("data: "):
                chunks.append(json.loads(line[6:]))
    assert saw_done and len(chunks) == 10


def test_prometheus_metrics_zero_kv_leaks(miniserve_server):
    with urllib.request.urlopen(f"{miniserve_server}/metrics", timeout=5) as r:
        text = r.read().decode("utf-8")
    assert "miniserve_requests_completed_total" in text
    assert "miniserve_kv_blocks_free 256" in text
