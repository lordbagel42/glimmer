#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8001}"
CTX="${CTX:-262144}"
# Slots share one unified CTX-token KV pool (--kv-unified). PARALLEL=1 keeps the DFlash2 tree draft;
# PARALLEL>1 makes this fork fall back to linear drafts.
PARALLEL="${PARALLEL:-4}"
BATCH="${BATCH:-1024}"
UBATCH="${UBATCH:-256}"
KV_GLOBAL="${KV_GLOBAL:-q4_0}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
DRAFT_N_MAX="${DRAFT_N_MAX:-15}"
DRAFT_SAMPLING="${DRAFT_SAMPLING:-probabilistic}"
DFLASH2_TREE_MAX_NODES="${DFLASH2_TREE_MAX_NODES:-16}"
PROSE_MODE="${PROSE_MODE:-smart}"
THREADS="${THREADS:-8}"
THREADS_BATCH="${THREADS_BATCH:-24}"
CPU_MASK="${CPU_MASK:-0x5555}"
VISION="${VISION:-cpu}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"
LOG="${LOG:-server.log}"
PIDFILE="${PIDFILE:-server.pid}"
FOREGROUND="${FOREGROUND:-0}"
WAIT_GPU="${WAIT_GPU:-0}"

MODEL="${MODEL:-models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fused.gguf}"
DRAFT="${DRAFT:-models/dflash-Muse-Glimmer-1.5-30B-iq2ffn-fr120k.gguf}"
MMPROJ_CPU="models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
MMPROJ_GPU="models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
BIN="llama.cpp/build/bin/llama-server"

SPEC_BASE=(
  --spec-draft-model "$DRAFT"
  --spec-type draft-dflash2
  --spec-draft-n-max "$DRAFT_N_MAX"
  --spec-draft-ngl 99
  --spec-draft-sampling "$DRAFT_SAMPLING"
)

case "$VISION" in
  cpu)
    MMPROJ="$MMPROJ_CPU"
    MM_ARGS=(--mmproj "$MMPROJ" --no-mmproj-offload --image-max-tokens "$IMAGE_MAX_TOKENS")
    SPEC_ARGS=("${SPEC_BASE[@]}")
    ;;
  gpu)
    MMPROJ="$MMPROJ_GPU"
    MM_ARGS=(--mmproj "$MMPROJ" --image-max-tokens "$IMAGE_MAX_TOKENS")
    SPEC_ARGS=()
    ;;
  off)
    MMPROJ=""
    MM_ARGS=()
    SPEC_ARGS=("${SPEC_BASE[@]}")
    ;;
  *)
    echo "VISION must be cpu, gpu, or off" >&2
    exit 1
    ;;
esac

if [ "$FOREGROUND" != "1" ]; then
  if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet local-glimmer.service 2>/dev/null; then
    echo "local-glimmer.service is already running (manage with: systemctl --user status|restart|stop local-glimmer)"
    exit 0
  fi
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "llama-server already running (PID $(cat "$PIDFILE")) on port $PORT"
    exit 0
  fi
fi

if [ "$WAIT_GPU" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  for _ in $(seq 1 30); do
    if [ -e /dev/nvidia0 ] && nvidia-smi -L >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

[ -x "$BIN" ] || {
  echo "missing $BIN" >&2
  exit 1
}
[ -f "$MODEL" ] || {
  echo "missing $MODEL" >&2
  exit 1
}
if [ "$VISION" != gpu ]; then
  [ -f "$DRAFT" ] || {
    echo "missing $DRAFT" >&2
    exit 1
  }
fi
if [ "$VISION" != off ]; then
  [ -f "$MMPROJ" ] || {
    echo "missing $MMPROJ" >&2
    exit 1
  }
fi

SPEC_ENV=(GGML_CUDA_GRAPH_OPT=1 DFLASH2_TREE_MAX_NODES="$DFLASH2_TREE_MAX_NODES")
case "$PROSE_MODE" in
  smart)
    SPEC_ENV+=(
      DFLASH2_TREE_TEMP="${DFLASH2_TREE_TEMP:-1.00}"
      DFLASH2_TREE_TYP_ALPHA="${DFLASH2_TREE_TYP_ALPHA:-0.50}"
      DFLASH2_FSD_BETA="${DFLASH2_FSD_BETA:-8.0}"
      DFLASH2_FSD_MIN_P="${DFLASH2_FSD_MIN_P:-0.10}"
      DFLASH2_FSD_TOP_P="${DFLASH2_FSD_TOP_P:-0.88}"
      DFLASH2_FSD_MAX_PMAX="${DFLASH2_FSD_MAX_PMAX:-0.65}"
    )
    ;;
  fast)
    SPEC_ENV+=(
      DFLASH2_TREE_TEMP="${DFLASH2_TREE_TEMP:-1.20}"
      DFLASH2_TREE_TYP_ALPHA="${DFLASH2_TREE_TYP_ALPHA:-0.55}"
      DFLASH2_TYPICAL_MIN_P="${DFLASH2_TYPICAL_MIN_P:-0.02}"
      DFLASH2_TYPICAL_MAX_SURP="${DFLASH2_TYPICAL_MAX_SURP:-4.5}"
      DFLASH2_TYPICAL_SURP_PEN="${DFLASH2_TYPICAL_SURP_PEN:-0.18}"
    )
    ;;
  lossless) ;;
  *)
    echo "PROSE_MODE must be smart, fast, or lossless" >&2
    exit 1
    ;;
esac

SERVER_ARGS=(
  --fit off
  --model "$MODEL"
  -ot "token_embd.weight=CPU"
  "${MM_ARGS[@]}"
  "${SPEC_ARGS[@]}"
  --n-gpu-layers 99
  --threads "$THREADS"
  --threads-batch "$THREADS_BATCH"
  --poll 0
  --cpu-mask "$CPU_MASK"
  --ctx-size "$CTX"
  --batch-size "$BATCH"
  --ubatch-size "$UBATCH"
  --parallel "$PARALLEL"
  --kv-unified
  --flash-attn on
  --cache-type-k "$KV_GLOBAL"
  --cache-type-v "$KV_GLOBAL"
  --cache-type-k-swa f16
  --cache-type-v-swa f16
  --reasoning-effort "$REASONING_EFFORT"
  --no-reasoning-preserve
  --jinja
  --temp 1.0
  --top-p 0.95
  --top-k 64
  --min-p 0.0
  --host 127.0.0.1
  --port "$PORT"
  --alias muse-glimmer-1.5-30b-uncensored
)

if [ "$FOREGROUND" = "1" ]; then
  exec env "${SPEC_ENV[@]}" "$BIN" "${SERVER_ARGS[@]}"
fi

nohup env "${SPEC_ENV[@]}" "$BIN" "${SERVER_ARGS[@]}" >"$LOG" 2>&1 &

pid=$!
echo "$pid" >"$PIDFILE"

for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "Muse Glimmer running: PID $pid, port $PORT (ctx=$CTX, kv=$KV_GLOBAL/f16, vision=$VISION, tree=$DFLASH2_TREE_MAX_NODES, mode=$PROSE_MODE)"
    exit 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "llama-server exited during startup; see $LOG" >&2
    tail -20 "$LOG" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  sleep 0.5
done

echo "timed out waiting for llama-server; see $LOG" >&2
exit 1
