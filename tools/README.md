# Model build tools

Rebuild the live target from `models/src/` (run from the project root):

```sh
L=llama.cpp
CUDA_VISIBLE_DEVICES= $L/build/bin/llama-quantize --allow-requantize --imatrix models/src/imatrix-bartowski.gguf \
  --tensor-type 'blk\.(6|7|8|46|47|48|49|50|51)\.ffn_down=iq3_s' \
  --output-tensor-type q4_k --token-embedding-type iq3_s \
  models/src/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf /tmp/glimmer-iq2s.gguf IQ2_S 16
tools/glimmer pack /tmp/glimmer-iq2s.gguf models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf
```

To take the attention rows of some layers from a second model, add `--qkv MODEL --layers 1,11`.

`tools/glimmer --help` lists all commands:

- `subset-head IN OUT ids.txt` keeps chosen rows of the DFlash2 FR-Spec head. `ids.txt` has one target token ID per line, and the count of rows must be a multiple of 256.
- `deploy new.env` copies `new.env` to `service.env`, restarts the service when the slots are idle, and rolls back if the service does not become healthy. It needs the `legion` lock.
- `lock` shows, takes and frees the work locks that all threads share. See [AGENTS.md](../AGENTS.md#work-locks).
- `ptx PACKAGE ENTRY OUT` compiles GPU kernels that are written in Blood. See [AGENTS.md](../AGENTS.md#gpu-kernels-in-blood).
- `start`, `stop`, `sync` and `check` are in the [main README](../README.md).
