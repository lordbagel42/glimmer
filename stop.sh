#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PIDFILE="${PIDFILE:-server.pid}"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet local-glimmer.service 2>/dev/null; then
  systemctl --user stop local-glimmer.service
  echo "stopped local-glimmer.service"
  rm -f "$PIDFILE"
  exit 0
fi

if [ ! -f "$PIDFILE" ]; then
  echo "not running"
  exit 0
fi

pid=$(cat "$PIDFILE")
if kill -0 "$pid" 2>/dev/null; then
  if [ -r "/proc/$pid/cmdline" ] && grep -aq 'llama-server' "/proc/$pid/cmdline"; then
    kill "$pid"
    for _ in $(seq 1 50); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "llama-server (PID $pid) did not stop" >&2
      exit 1
    fi
    echo "stopped llama-server (PID $pid)"
  else
    echo "stale pidfile; PID $pid is not llama-server"
  fi
else
  echo "not running"
fi

rm -f "$PIDFILE"
