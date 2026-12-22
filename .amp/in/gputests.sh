#!/usr/bin/env bash
L=.amp/in/logs; B=llama.cpp/build/bin
for a in muse-glimmer qwen4exp; do $B/test-llama-archs -a $a > $L/archs-$a-gpu.log 2>&1; echo "archs $a: $?"; done
GPU=1 .amp/in/qsa-test > $L/qsa-test-gpu.log 2>&1; echo "qsa-test GPU: $?"
for s in 1 2 3 4; do CK=1 V=1 SEED=$s GPU=1 .amp/in/qsa-test 2>&1 | grep -E "^C|first" > $L/qsa-seed$s-gpu.log; done
