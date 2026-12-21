#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

jobs=$(nproc)
if ((jobs > 6)); then jobs=6; fi
if [[ -r /sys/fs/cgroup/memory.max ]]; then
  limit=$(cat /sys/fs/cgroup/memory.max)
  if [[ $limit != max ]]; then
    slots=$((limit / 1610612736))
    if ((slots < 1)); then slots=1; fi
    if ((jobs > slots)); then jobs=$slots; fi
  fi
fi

cmake -S llama.cpp -B build/orb -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG=-g0 -DCMAKE_C_FLAGS_DEBUG=-g0 \
  -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build/orb -j "${CMAKE_BUILD_PARALLEL_LEVEL:-$jobs}" --target llama-server test-chat test-grammar-parser
ctest --test-dir build/orb --output-on-failure --no-tests=error -R '^(test-chat|test-grammar-parser)$'
