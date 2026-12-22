#!/bin/sh
# usage: run.sh [build dir]
R=$(cd "$(dirname "$0")/../../../.." && pwd); B=${1:-$R/build/orb}
g++ -std=c++17 -O1 -g -I$R/llama.cpp/include -I$R/llama.cpp/ggml/include "$R/.amp/in/orb-backup/qsa-test/test.cpp" -o /tmp/qsa-test -L$B/bin -lllama -lggml -lggml-base -Wl,-rpath,$B/bin && /tmp/qsa-test
