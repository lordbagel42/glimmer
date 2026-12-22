#!/usr/bin/env bash
# one measurement window of at most 28 minutes. every window has its own dense reference at the same context lengths
pkill -fx .amp/in/plan # the CPU measurement must not disturb a window
# usage: window.sh <0-6>. it takes the GPU lock, and exits without any change if the VRAM is in use. it never touches the live service
cd /home/raygen/Projects/glimmer-kvqsa || exit 1
A=${AT:-16384,32768,65536,131072,196608,250000}
F="warpeace.txt --facts --at ${AT:-16384,131072,250000}"; C="code.txt --at $A"
case $1 in
    0) exec bash -c '.amp/in/gputests.sh; VERBOSE=1 SHOW=1 PERF=1 .amp/in/eval.sh w0 warpeace.txt --facts --at 8192,16384 --steps 64 --cfg 16384:0,2048:0,0:0' ;;
    1) a="w1-facts $F --cfg 2048:0" ;;
    2) a="w2-facts $F --cfg 4096:0" ;;
    3) a="w3-facts $F --cfg 2048:12288" ;;
    4) a="w4-facts $F --cfg 4096:12288" ;;
    5) LD_LIBRARY_PATH=.amp/in/base-bin .amp/in/base-bin/test-llama-archs -a muse-glimmer > .amp/in/logs/archs-muse-glimmer-base-gpu.log 2>&1; echo "base archs: $?"; a="w5-code $C --cfg 16384:0:0:16384,2048:0,4096:0,0:0:256" ;;
    6) a="w6-code $C --cfg 2048:12288,4096:12288" ;;
    *) echo "window 0-6"; exit 1 ;;
esac
VERBOSE=1 PERF=1 SHOW=1 exec .amp/in/eval.sh $a
