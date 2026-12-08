#!/usr/bin/env python3
"""c1 / c2 / c4 decode speed on coding prompts, monokernel on vs off (copied from runs/20261125-dspark-lowlat; the server
runs at most 4 requests at once, so c4 is its top concurrency). Run inside the container.

Usage: bench_spec.py <label> <out.json>

Every request is a streamed chat completion with temperature 1.0 and top_p 0.95 (the golden's sampling),
a fixed seed per request and max_tokens 1024, over the same 20 coding prompts for every server. Phases:
warmup, then c1, c2 and c4, twice each (pass 1, pass 2) so the pass-to-pass spread is visible.
Per request: time to first streamed token, decode tokens/s = (completion_tokens - 1) / (last - first
streamed token) and mean inter-token latency. Per phase: wall time, total output tokens, the epoch window
(summarize.py uses it to average the server's own accept length over the phase).
"""
import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:30000/v1/chat/completions"
MODEL = "moonshotai/Kimi-K3.1-Pro"
MAX_TOKENS = 1024

PROMPTS = [
    "Implement an LRU cache in Python with O(1) get and put. Include type hints and a short usage example.",
    "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>. Handle escaped quotes.",
    "Here is a buggy function. Find and fix the bug and explain it.\n```python\ndef moving_average(xs, k):\n    out = []\n    for i in range(len(xs)):\n        window = xs[i:i+k]\n        out.append(sum(window)/k)\n    return out\n```",
    "Write a SQL query that returns the top 3 customers by total order value per country, given tables customers(id, name, country) and orders(id, customer_id, total).",
    "Write a bash script that finds the 10 largest files under a directory and prints their sizes in human-readable form.",
    "Implement Dijkstra's algorithm in C++ using a priority queue. The input is an adjacency list.",
    "Write a TypeScript React hook useDebouncedValue<T>(value: T, delayMs: number) and show how to use it in a search box.",
    "Write pytest unit tests for a function slugify(text) that lowercases, strips punctuation and joins words with hyphens.",
    "Refactor this Go code to avoid the nested loops and state the complexity before and after.\n```go\nfunc common(a, b []int) []int {\n  var r []int\n  for _, x := range a {\n    for _, y := range b {\n      if x == y { r = append(r, x) }\n    }\n  }\n  return r\n}\n```",
    "Write a Python script using argparse that renames all .jpeg files in a folder to .jpg recursively, with a --dry-run flag.",
    "Implement a thread-safe bounded blocking queue in Java using ReentrantLock and Conditions.",
    "Implement binary search for the first element >= target in a sorted array, in Python, with edge-case tests.",
    "Write a Dockerfile for a FastAPI app with a multi-stage build and a non-root user.",
    "Write a Python decorator that retries a function with exponential backoff and jitter, with configurable exception types.",
    "Implement a trie with insert, search and startsWith in JavaScript, with a few tests.",
    "Write a HIP kernel for vector addition and the host code to allocate, launch and verify it.",
    "Convert this recursive function to an iterative one and keep the memoization.\n```python\ndef fib(n, memo={}):\n    if n < 2: return n\n    if n in memo: return memo[n]\n    memo[n] = fib(n-1) + fib(n-2)\n    return memo[n]\n```",
    "Write a regular expression and Python code to extract all ISO-8601 dates (YYYY-MM-DD) from a text and validate them.",
    "Write a Kubernetes Deployment and Service manifest for an nginx app with 3 replicas and a readiness probe.",
    "Implement merge sort in Python and analyze its time and space complexity.",
]


def one_request(job):
    idx, prompt, seed, max_tokens = job
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    usage = None
    finish = None
    pieces = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if piece:
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
                    pieces.append(piece)
    tokens = (usage or {}).get("completion_tokens")
    out = {
        "idx": idx,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": tokens,
        "finish_reason": finish,
        "ttft_s": round(first - t0, 3) if first else None,
        "total_s": round(time.time() - t0, 3),
        "text_head": "".join(pieces)[:160],
    }
    if tokens and first and last and last > first and tokens > 1:
        out["decode_tok_s"] = round((tokens - 1) / (last - first), 2)
        out["itl_ms"] = round(1000 * (last - first) / (tokens - 1), 3)
    return out


def phase(name, concurrency, n_requests, seed_base, max_tokens=MAX_TOKENS):
    jobs = [
        (i, PROMPTS[i % len(PROMPTS)], seed_base + i, max_tokens) for i in range(n_requests)
    ]
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one_request, jobs))
    t_end = time.time()
    wall = t_end - t_start
    toks = sum(r["completion_tokens"] or 0 for r in results)
    tps = [r["decode_tok_s"] for r in results if "decode_tok_s" in r]
    itl = [r["itl_ms"] for r in results if "itl_ms" in r]
    ttft = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    summary = {
        "name": name,
        "concurrency": concurrency,
        "requests": n_requests,
        "start_epoch": t_start,
        "end_epoch": t_end,
        "wall_s": round(wall, 2),
        "output_tokens": toks,
        "agg_tok_s": round(toks / wall, 1),
        "user_decode_tok_s_mean": round(statistics.mean(tps), 2) if tps else None,
        "user_decode_tok_s_median": round(statistics.median(tps), 2) if tps else None,
        "itl_ms_mean": round(statistics.mean(itl), 3) if itl else None,
        "ttft_s_mean": round(statistics.mean(ttft), 3) if ttft else None,
        "finish_length": sum(1 for r in results if r["finish_reason"] == "length"),
    }
    print(
        f"{name:10s} c={concurrency} n={n_requests} wall={summary['wall_s']}s "
        f"user_tok/s mean={summary['user_decode_tok_s_mean']} median={summary['user_decode_tok_s_median']} "
        f"itl={summary['itl_ms_mean']}ms agg={summary['agg_tok_s']} tok/s ttft={summary['ttft_s_mean']}s "
        f"len-capped={summary['finish_length']}",
        flush=True,
    )
    return {"summary": summary, "requests": results}


def main() -> None:
    label, out_path = sys.argv[1], sys.argv[2]
    out = {"label": label, "max_tokens": MAX_TOKENS, "phases": []}
    print(f"[{label}] warmup", flush=True)
    # c2 is the smallest width the wide KDA launch serves (2 requests x 6 rows = 12 rows > NARROW 8); warm every width.
    phase("warmup-c1", 1, 4, 900, max_tokens=96)
    phase("warmup-c2", 2, 4, 920, max_tokens=96)
    phase("warmup-c4", 4, 4, 950, max_tokens=96)
    for p in (1, 2):
        out["phases"].append(phase(f"c1-pass{p}", 1, 12, 1000 * p))
        out["phases"].append(phase(f"c2-pass{p}", 2, 16, 1000 * p + 300))
        out["phases"].append(phase(f"c4-pass{p}", 4, 24, 1000 * p + 500))
        with open(out_path, "w") as f:  # keep partial results if a later phase fails
            json.dump(out, f, indent=1)
    print(f"[{label}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
