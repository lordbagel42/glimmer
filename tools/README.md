# Model build tools

Rebuild the live target from `models/src/` (run from the project root):

```sh
L=llama.cpp
CUDA_VISIBLE_DEVICES= $L/build/bin/llama-quantize --allow-requantize --imatrix models/src/imatrix-bartowski.gguf \
  --tensor-type 'blk\.(6|7|8|46|47|48|49|50|51)\.ffn_down=iq3_s' \
  --output-tensor-type q4_k --token-embedding-type iq3_s \
  models/src/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf /tmp/glimmer-iq2s.gguf IQ2_S 16
g++ -O2 -std=c++17 -I$L/ggml/include tools/pack_glimmer_fused.cpp -L$L/build/bin -lggml -lggml-base -Wl,-rpath,$PWD/$L/build/bin -o /tmp/pack_glimmer_fused
/tmp/pack_glimmer_fused /tmp/glimmer-iq2s.gguf models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf
```

`subset_fr_head` keeps chosen rows of the DFlash2 FR-Spec head (`ids.txt`, one target token id per line, count a multiple of 256).
`deploy.sh new.env` copies `new.env` to `service.env`, restarts the service when slots are idle, and rolls back if it does not come up healthy. It needs the `legion` lock.
`lock.py` shows, takes and frees the work locks that all threads share. See [AGENTS.md](../AGENTS.md#work-locks).
