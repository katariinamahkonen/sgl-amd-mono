#!/usr/bin/env bash
# Kimi-K3.1: the DSA wide hand-off (wide.py's P + Q launches around SGLang's attention on the DSA layers), 8 Dec 2026.
# Per arm: a greedy smoke test (smoke.py), then bench_spec.py (decode speed c1/c2/c4, 2 passes) on the same settings as
# runs/20261208-wide-baseline. Profiles only with PROFILE=1.
#   STAGES (default): "dsa"   (off = the baseline's coverage on the same overlay)   CONCS (default): "1 2 4"
# Env: IMAGE  WAIT_SECS=2700  SKIP_BENCH=0  PROFILE=0
# Results: results/smoke-<arm>.txt, results/bench-<arm>.json, results/accept_len.txt, server_logs/.
# Start with:  cd ~/20261208-dsa-build && setsid nohup bash ./run.sh > run.log 2>&1 < /dev/null &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT}"
mkdir -p results server_logs

if [[ -z "${HF_TOKEN:-}" && -f "${HOME}/inference-testing/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${HOME}/inference-testing/.env"
  set +a
fi

IMAGE="${IMAGE:-lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261201}"
PORT=30000
HF_HUB_HOST="/shared_nfs/huggingface/hub"
WAIT_SECS="${WAIT_SECS:-2700}"
STAGES="${STAGES:-dsa}"
CONCS="${CONCS:-1 2 4}"
SKIP_BENCH="${SKIP_BENCH:-0}"
PROFILE="${PROFILE:-0}"

log() { echo "[$(date -Is)] $*"; }

if docker ps --format '{{.Names}}' | grep -q '^k31-'; then log "a k31-* container is running; not starting"; exit 1; fi
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then log "a server already answers on port ${PORT}; not starting"; exit 1; fi
[[ -d "${HF_HUB_HOST}" ]] || { echo "no HF cache at ${HF_HUB_HOST}" >&2; exit 1; }
# GPU dumps are disabled in every container below (HSA_COREDUMP_PATTERN=/dev/null); still record the free space in /home.
log "free space: $(df -h ~ | tail -n 1)"
log "node $(hostname), image ${IMAGE}, stages: ${STAGES}, concurrencies: ${CONCS}"
docker pull "${IMAGE}" || log "pull failed; using the local image if present"

COMMON_DOCKER=(
  --ipc=host --network=host --shm-size=128G --group-add video
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
  --device=/dev/kfd --device=/dev/dri
  --workdir=/workdir --entrypoint=bash
  -v "${ROOT}:/workdir"
  -v "${HF_HUB_HOST}:/root/.cache/huggingface/hub"
  -e "HF_TOKEN=${HF_TOKEN:-}" -e "PROFILE_STEPS=40" -e HSA_COREDUMP_PATTERN=/dev/null
)

log "pre-check: the overlay and the SGLang files"
docker run --rm "${COMMON_DOCKER[@]}" "${IMAGE}" /workdir/precheck.sh > results/precheck.txt 2>&1
cat results/precheck.txt
if ! tail -n 1 results/precheck.txt | grep -qx "PRECHECK OK"; then log "pre-check failed: not starting"; exit 1; fi

NAME=""

start_server() {
  local arm="$1" deadline
  NAME="k31-dsa-${arm}"
  docker rm -f "${NAME}" >/dev/null 2>&1 || true
  log "starting ${arm} server"
  docker run -d --name="${NAME}" --stop-timeout 180 "${COMMON_DOCKER[@]}" "${IMAGE}" /workdir/run_server.sh "${arm}"
  deadline=$((SECONDS + WAIT_SECS))
  until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    if ! docker ps --format '{{.Names}}' | grep -qx "${NAME}"; then
      log "${arm} server exited before becoming healthy"
      docker logs "${NAME}" > "${ROOT}/server_logs/container-${arm}.log" 2>&1 || true
      tail -n 60 "${ROOT}/server_logs/server-${arm}.log" >&2 || true
      return 1
    fi
    if (( SECONDS >= deadline )); then log "${arm} server did not become healthy in ${WAIT_SECS}s"; return 1; fi
    sleep 20
  done
  log "${arm} server is healthy"
}

stop_server() {
  local arm="$1" slog="${ROOT}/server_logs/server-${arm}.log"
  docker logs "${NAME}" > "${ROOT}/server_logs/container-${arm}.log" 2>&1 || true
  {
    echo "== wide (coverage, launches, errors)"
    grep -aE "k31 wide|wide backbone raised|launch top-k|launch sort|warmup:|weight copies|layers: torch|bucket " "${slog}" | cut -c1-400 | head -n 80
    echo "== errors"
    grep -aiE "Traceback|RuntimeError|Error|OOM|LLVM" "${slog}" | grep -av "metrics_context\|not JSON serializable" | cut -c1-300 | head -n 40
  } > "${ROOT}/results/${arm}-log-excerpts.txt" 2>&1 || true
  # Rule: after any GPU fault, look for leftover core dumps before anything else.
  if grep -a -qE "Memory Fault|HSA_STATUS_ERROR_MEMORY_FAULT" "${slog}" "${ROOT}/server_logs/container-${arm}.log" 2>/dev/null; then
    log "MEMORY FAULT in ${arm}; leftover dumps: $(find ~ -maxdepth 4 -name 'gpucore*' -printf '%s %p\n' 2>/dev/null | head -n 20)"
  fi
  log "stopping ${arm} server"
  docker rm -f "${NAME}" >/dev/null 2>&1 || true
}

for arm in ${STAGES}; do
  if start_server "${arm}"; then
    status=ok
    log "smoke ${arm}"
    docker exec -e PYTHONUNBUFFERED=1 "${NAME}" python3 /workdir/smoke.py "${arm}" "/workdir/results/smoke-${arm}.txt" \
      || { log "smoke ${arm} failed"; status=smoke-failed; }
    if [[ "${SKIP_BENCH}" != "1" ]]; then
      log "bench ${arm}"
      docker exec -e PYTHONUNBUFFERED=1 "${NAME}" python3 /workdir/bench_spec.py "${arm}" "/workdir/results/bench-${arm}.json" \
        || { log "bench ${arm} failed"; status=bench-failed; }
    fi
    if [[ "${PROFILE}" == "1" ]]; then
      for c in ${CONCS}; do
        label="${arm}-c${c}"
        log "profile ${label}"
        docker exec -e PYTHONUNBUFFERED=1 -e "PROFILE_STEPS=40" "${NAME}" \
          python3 /workdir/profile_decode.py "${label}" "${c}" "/workdir/profiles/${label}" \
          || { log "profile ${label} failed"; status=profile-failed; }
      done
    fi
    echo "${status}" > "results/${arm}.status"
  else
    echo "server-failed" > "results/${arm}.status"
  fi
  stop_server "${arm}"
done

python3 "${ROOT}/accept_len.py" ${STAGES} > "${ROOT}/results/accept_len.txt" 2>&1 || log "accept_len failed"
log "all stages done"
for arm in ${STAGES}; do echo "${arm}: $(cat "results/${arm}.status" 2>/dev/null)"; done
# Any leftover GPU core dump in /home would be a rule violation: report.
find ~ -maxdepth 4 -name 'gpucore*' -printf 'LEFTOVER DUMP %s %p\n' 2>/dev/null | head -n 20
