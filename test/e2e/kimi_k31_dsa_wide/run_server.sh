#!/usr/bin/env bash
# Kimi-K3.1-Pro, MI355X low-latency recipe with DFLASH block 6 (verify width 6): TP8, --max-running-requests 4, radix
# cache on, HiCache off. The same server as runs/20261208-wide-baseline (the baseline is the `off` arm here: the same
# overlay with SGLANG_AMD_MONO_K31_WIDE_DSA=0, i.e. the wide launch on the KDA layers only).
#   dsa   overlay_dsa: the wide launch on KDA and DSA layers (P + Q around SGLang's attention), + the SGLang pre-V-up hook
#   off   overlay_dsa with SGLANG_AMD_MONO_K31_WIDE_DSA=0 (the baseline's coverage, the hook unused)
# Run inside the container. Logs to /workdir/server_logs/server-<arm>.log.
set -euo pipefail
cd /workdir
mkdir -p server_logs

ARM="${1:?usage: run_server.sh dsa|off}"
case "${ARM}" in
  dsa) ;;
  off) export SGLANG_AMD_MONO_K31_WIDE_DSA=0 ;;
  *) echo "usage: run_server.sh dsa|off" >&2; exit 1 ;;
esac

# the SGLang side of the hook: the image's two files, replaced by the overlay (the originals must be the image's)
SGL_ROOT="$(python3 -c 'import os, sglang; print(os.path.dirname(sglang.__file__))')"
for f in srt/models/kimi_k3.py srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py; do
  cmp -s "${SGL_ROOT}/${f}" "/workdir/sglang_orig/${f}" || { echo "SGLang ${f} is not the image's; not overlaying" >&2; exit 1; }
  cp "/workdir/sglang_overlay/${f}" "${SGL_ROOT}/${f}"
done

export PYTHONPATH="/workdir/overlay_dsa${PYTHONPATH:+:${PYTHONPATH}}"
python3 -c 'import os, sgl_amd_mono.kimi_k31.wide as w; print("SGL_AMD_MONO", w.__file__); assert w.__file__.startswith("/workdir/overlay_dsa/")' \
  > "server_logs/overlay-check-${ARM}.txt" 2>&1 || { cat "server_logs/overlay-check-${ARM}.txt" >&2; echo "overlay not active" >&2; exit 1; }

export SGLANG_USE_AITER=1
export SGLANG_AITER_K3_OPT=1
export AITER_FLYDSL_FORCE=1
export AITER_SITUV2_A8W4=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.95
export SGLANG_ROCM_RUNTIME_RESERVE_GB=6
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
export HSA_USERPTR_FOR_PAGED_MEM=0
export PYTHONUNBUFFERED=1
# GPU core dumps are 50+ GB each and /home is shared NFS: never write them (see .cursor/rules/no-gpu-core-dumps-in-home.mdc)
export HSA_COREDUMP_PATTERN=/dev/null
ulimit -c 0

PREFILL_GRAPH_ARGS=()
if python3 -m sglang.launch_server --help 2>&1 | grep -q -- "--cuda-graph-backend-prefill"; then
  PREFILL_GRAPH_ARGS=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 256 512 768 1024 1536 2048 3072 4096)
fi

exec sglang serve \
  --trust-remote-code \
  --model-path moonshotai/Kimi-K3.1-Pro \
  --tp-size 8 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 16384 \
  --max-running-requests 4 \
  --cuda-graph-max-bs-decode 4 \
  --schedule-policy lpm \
  --prefill-decode-interval 16 \
  --max-mamba-cache-size 60 \
  --mamba-radix-cache-strategy extra_buffer_lazy \
  ${PREFILL_GRAPH_ARGS[@]+"${PREFILL_GRAPH_ARGS[@]}"} \
  --enable-amd-monokernel \
  --weight-loader-prefetch-checkpoints \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  --host 0.0.0.0 \
  --port 30000 \
  --watchdog-timeout 12000 \
  --admin-api-key k31-profile-local \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Kimi-K3.1-Dflash2-Preview \
  --speculative-dflash-block-size 6 \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --speculative-draft-attention-backend triton \
  --enable-linear-replayssm-spec \
  >"server_logs/server-${ARM}.log" 2>&1
