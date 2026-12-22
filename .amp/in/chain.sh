#!/usr/bin/env bash
# chain.sh <windows...>: for each window take legion, run it, free legion, then leave 5 minutes for other threads. stops at the first problem
cd /home/raygen/Projects/glimmer-kvqsa || exit 1
K=/home/raygen/Projects/glimmer/tools/lock.py; G=/tmp/glimmer-gpu.lock
for n in "$@"; do
    until python3 $K take legion "KVQSA window $n: dense vs sparse at 256K" --minutes 60 --wait 30; do sleep 30; done
    # jobs that wait for the GPU lock can use a part of the 60 minutes, so keep the lock fresh
    ( while sleep 1500; do python3 $K take legion "KVQSA window $n: dense vs sparse at 256K" --minutes 60; done ) & r=$!
    .amp/in/live.sh $n > .amp/in/logs/live-$n.out 2>&1
    for _ in $(seq 180); do grep -q "DONE, unlock\|HALT is set" .amp/in/logs/live-$n.out && break; sleep 1; done
    pkill -P $r; kill $r
    if grep -q "HEALTH FAILED" .amp/in/logs/live-$n.out || ! grep -q "DONE, unlock" .amp/in/logs/live-$n.out; then touch .amp/in/run/HALT; echo "PROBLEM in window $n, legion stays locked"; exit 1; fi
    python3 $K free legion
    grep -qE "work exit (0|124)$" .amp/in/logs/live-$n.out || { echo "window $n did not complete"; exit 1; }
    echo "window $n complete $(date +%T)"; sleep 300
done
echo "ALL DONE"
