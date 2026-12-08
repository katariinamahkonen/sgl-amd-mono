# Kimi-K3.1 wide monokernel, DSA layers: serving harness

Serving harness for the DSA hand-off in `sgl_amd_mono/kimi_k31/wide.py`. The full report (results, fixes, open items)
is in `docs/kimi-k31-dsa-wide-handoff.md` on `katariinamahkonen/sglang`, branch `k31-dsa-pre-vup-hook`.

- `run.sh`: starts the server, runs `smoke.py` (greedy), `bench_spec.py` (c1/c2/c4, 2 passes) and `accept_len.py`.
  `STAGES=dsa` (default) or `STAGES=off`; `SKIP_BENCH=1`; `PROFILE=1`.
- `run_server.sh`: arm `dsa` runs the DSA path; arm `off` sets `SGLANG_AMD_MONO_K31_WIDE_DSA=0`.
- `precheck.sh`: SGLang file checks, attribute names, CPU-only build of K/P/Q per bucket, wave-tile rule.
- `results/`: smoke outputs (`smoke-dsa.txt`, `smoke-off.txt`), bench (`bench-dsa.json`, baseline `bench-wide-baseline.json`),
  acceptance (`accept_len-dsa.txt`), and the `off` arm's log excerpts.

Staging expected in the run directory: `overlay_dsa/` (a copy of this repo's `sgl_amd_mono/`), `sglang_overlay/` (the
patched SGLang files from the `k31-dsa-pre-vup-hook` branch) and `sglang_orig/` (the image's original two files).
