#!/usr/bin/env python3
"""Mean accept length per bench phase: the server's own `Decode batch ... accept len` log lines (TP0) inside each
phase's wall window. Usage (in the run dir): python3 accept_len.py [arm ...] > results/accept_len.txt"""
import datetime, json, os, re, statistics, sys
LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0 .*#running-req: (\d+).*accept len: ([\d.]+)")
print("mode phase  accept_len  (decode-batch log lines, steady-state: running-req == concurrency)")
for mode in (sys.argv[1:] or ("main", "pr220", "pr220-nodsa")):
    if not os.path.exists(f"results/bench-{mode}.json"):
        continue
    lines = []
    for ln in open(f"server_logs/server-{mode}.log", errors="replace"):
        m = LINE.match(ln)
        if m:
            t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp()
            lines.append((t, int(m.group(2)), float(m.group(3))))
    bench = json.load(open(f"results/bench-{mode}.json"))
    for ph in bench["phases"]:
        s = ph["summary"]
        c = s["concurrency"]
        xs = [a for t, r, a in lines if s["start_epoch"] <= t <= s["end_epoch"] and r == c]
        print(f"{mode:12s} {s['name']:10s} {statistics.mean(xs):.3f}  (n={len(xs)})" if xs else f"{mode} {s['name']} no lines")
