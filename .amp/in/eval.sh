#!/usr/bin/env bash
# eval.sh <log name> <doc> <qsa-eval options>: run qsa-eval and sample the VRAM and the clocks each second
n=$1; doc=$2; shift 2
M=.amp/in/models/qsa-heads.gguf,/home/raygen/Projects/local-glimmer/models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 500 > .amp/in/logs/$n.smi & S=$!
.amp/in/qsa-eval $M .amp/in/$doc "$@" > .amp/in/logs/$n.log 2> .amp/in/logs/$n.err; rc=$?
kill $S; exit $rc
