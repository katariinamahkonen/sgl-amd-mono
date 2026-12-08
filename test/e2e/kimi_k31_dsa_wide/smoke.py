#!/usr/bin/env python3
"""Greedy smoke test: three short chat completions (temperature 0) and their text, so a wrong layer shows up as
garbage before the bench. Usage (inside the container): smoke.py <label> <out.txt>"""
import json
import sys
import urllib.request

URL = "http://127.0.0.1:30000/v1/chat/completions"
MODEL = "moonshotai/Kimi-K3.1-Pro"
PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List the planets of the solar system in order from the sun, comma-separated.",
]


def ask(prompt):
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 200,
        }
    ).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    return (msg.get("content") or "") + (f"\n[reasoning] {msg['reasoning_content'][:300]}" if msg.get("reasoning_content") else ""), out["usage"]


label, path = sys.argv[1], sys.argv[2]
with open(path, "w") as f:
    for p in PROMPTS:
        text, usage = ask(p)
        print(f"== {label}: {p}\n{text}\n-- usage {usage}\n", flush=True)
        f.write(f"== {p}\n{text}\n-- usage {usage}\n\n")
