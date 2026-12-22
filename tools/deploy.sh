#!/usr/bin/env bash
# Swap local-glimmer to the config in $1 (a service.env file); roll back if it does not come up healthy.
set -u
ROOT=/home/raygen/Projects/local-glimmer
NEW_ENV=$1
"$(dirname "$0")/lock.py" check legion || exit 1
SC="sudo -n -u raygen XDG_RUNTIME_DIR=/run/user/1000 systemctl --user"

busy() { curl -s http://127.0.0.1:8001/slots | python3 -c 'import sys,json; print(sum(x["is_processing"] for x in json.load(sys.stdin)))' 2>/dev/null || echo 0; }
for _ in $(seq 1 120); do
  [ "$(busy)" = 0 ] && break
  sleep 0.5
done
echo "busy slots at swap: $(busy)"

backup=$(mktemp -d) || exit 1
trap 'rm -rf "$backup"' EXIT
if [ -f "$ROOT/service.env" ]; then
  cp "$ROOT/service.env" "$backup/prev" || exit 1
fi
cp "$NEW_ENV" "$ROOT/service.env" || exit 1

t0=$(date +%s.%N)
$SC restart local-glimmer.service
ok=0
for _ in $(seq 1 240); do
  if curl -fsS http://127.0.0.1:8001/health >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 0.25
done
t1=$(date +%s.%N)

if [ $ok = 1 ]; then
  python3 -c "print('healthy after %.1fs' % ($t1-$t0))"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  exit 0
fi

echo "new config failed, rolling back" >&2
sudo -n journalctl _SYSTEMD_USER_UNIT=local-glimmer.service --since "-2min" --no-pager -o cat | tail -15 >&2
if [ -f "$backup/prev" ]; then cp "$backup/prev" "$ROOT/service.env"; else rm -f "$ROOT/service.env"; fi
$SC restart local-glimmer.service
for _ in $(seq 1 240); do
  curl -fsS http://127.0.0.1:8001/health >/dev/null 2>&1 && break
  sleep 0.25
done
curl -s http://127.0.0.1:8001/health
echo
exit 1
