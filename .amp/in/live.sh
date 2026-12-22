#!/usr/bin/env bash
# live.sh <0-6>: run one window with the live service stopped (approved by raygen on 2026-12-22 for windows 0-6, 28 minutes each)
# a separate guardian holds the lock, starts the service again and checks /health, also if this script is killed
cd /home/raygen/Projects/glimmer-kvqsa || exit 1
n=$1; T=.amp/in/run/$n; mkdir -p .amp/in/run; rm -f $T.*
LOCK=${LOCK:-/tmp/glimmer-gpu.lock}; URL=${URL:-http://127.0.0.1:8001}; LIMIT=${LIMIT:-27m}; WORK=${WORK:-.amp/in/window.sh}
read -ra SC <<< "${SC:-sudo -n -u raygen XDG_RUNTIME_DIR=/run/user/1000 systemctl --user}"
say() { echo "$(date +%T) $*"; }
healthy() { curl -fsS -m 3 "$URL/health" >/dev/null 2>&1; }
vram() { [ -n "$SIM" ] && echo 5 || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }

guardian() {
    trap '' TERM INT HUP
    tail --pid="$1" -f /dev/null
    [ -s $T.sid ] && { pkill -TERM -s "$(cat $T.sid)"; sleep 2; pkill -KILL -s "$(cat $T.sid)"; }
    if [ -e $T.stopped ]; then
        "${SC[@]}" start local-glimmer.service 9>&-
        for _ in $(seq 240); do healthy && break; sleep 0.5; done
        if healthy; then say "RESTORED"; else say "HEALTH FAILED"; fi
    fi
    say "DONE, unlock"
}

exec 9>>"$LOCK"; flock 9; say "lock"
[ -e .amp/in/run/HALT ] && { say "HALT is set"; exit 1; }
guardian $$ & disown
if "${SC[@]}" is-active --quiet local-glimmer.service 9>&-; then
    idle=0
    for _ in $(seq 900); do
        b=$(curl -fsS -m 3 "$URL/slots" 2>/dev/null | python3 -c 'import sys,json; print(sum(x["is_processing"] for x in json.load(sys.stdin)))' 2>/dev/null)
        [ "$b" = 0 ] && idle=$((idle + 1)) || idle=0
        [ $idle -ge 11 ] && break; sleep 1
    done
    [ $idle -ge 11 ] || { say "NOT IDLE for 15 minutes, service not stopped"; exit 1; }
    say "stop service"; touch $T.stopped
    "${SC[@]}" stop local-glimmer.service 9>&- || { say "stop failed"; exit 1; }
else
    say "SERVICE WAS ALREADY STOPPED, leave it so"
fi
for _ in $(seq 30); do [ "$(vram)" -le 1500 ] && break; sleep 1; done
[ "$(vram)" -le 1500 ] || { say "VRAM BUSY: $(vram) MiB"; nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader; exit 75; }
say "work start, $(vram) MiB, $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C, load $(cut -d' ' -f1 /proc/loadavg)"
setsid timeout -k 10 "$LIMIT" $WORK "$n" 9>&- & w=$!; echo $w > $T.sid
trap 'say "signal"; exit 1' TERM INT HUP
wait $w; say "work exit $?"
