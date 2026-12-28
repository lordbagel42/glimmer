# Glimmer

Muse Glimmer 1.5 30B Uncensored running locally at **256K context (`262,144` tokens)** on LEGION's RTX 4080 Laptop GPU (12 GB, 175 W `max-power` profile).

## Develop in an Amp orb

Clone `lordbagel42/glimmer`. The patched [llama.cpp](llama.cpp/) source is part of this repository. No submodule, model weights, credentials or GPU are required for the CPU checks.

On Debian 12, run `.agents/setup` from the root. Amp runs it automatically before it saves a fresh snapshot. It installs build dependencies and builds the CPU server in `build/orb/bin`. After an edit, run `tools/glimmer check` to rebuild and run the grammar and chat tests, including the Muse templates. Use `CMAKE_BUILD_PARALLEL_LEVEL=2` to limit memory use. These checks do not test CUDA kernels, generation quality or throughput.

## Sync source to LEGION

The [timer](systemd/glimmer-sync.timer) checks GitHub each minute. It fetches all branches into `/home/raygen/Projects/glimmer`. Only a clean `main` advances, and only by fast-forward. Local changes delay the update. If history diverges, inspect `git log --oneline --left-right main...origin/main` before you reconcile it. To test an orb branch separately, run `git worktree add --detach ../glimmer-test origin/BRANCH` from the runner checkout.

The sync does not execute incoming scripts, build CUDA, or restart the live service in `/home/raygen/Projects/local-glimmer`. The [live unit](systemd/local-glimmer.service) records that separate installation. Keep model files, `service.env`, logs and cache data outside Git.

To install or update the sync on LEGION, first check that `amp` owns the checkout and `origin` fetches from `https://github.com/lordbagel42/glimmer.git`. Review the script and units before installation. The timer runs the installed copy, so a change to the sync itself requires a new installation.

```sh
tools/glimmer --help >/dev/null   # builds build/glimmer
sudo install -Dm755 build/glimmer /usr/local/libexec/glimmer
sudo install -m644 systemd/glimmer-sync.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now glimmer-sync.timer
journalctl -u glimmer-sync.service -n 20
```

For GPU checks on LEGION, build in a separate worktree with the CUDA toolkit and the RTX 4080 target. Do not run `tools/glimmer start` or `tools/glimmer deploy` against the live service as a build check.

```sh
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
  '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;q4_1-q4_1'
cmake --build llama.cpp/build -j 4 --target llama-server llama-quantize
```

## Stack

- **Target:** `models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf` (8.50 GiB, 100% unpruned 30B, ~2.62 bpw), quantized from `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` `Q8_0` with `bartowski/Muse-Glimmer-1.5-30B-GGUF`'s imatrix. Same `IQ2_S` mix as before (`IQ2_XS` FFN/QKV, `IQ3_S` `attn_output`, `Q4_K` `attn_v` and LM head), but **15 `ffn_down` layers at `IQ3_S`** (0-8 and 46-51, was 0-5). Then fused `attn_qkv` `[wq; wqkv_gate; wk]` + packed `ffn_up` `[ffn_gate; ffn_up]`, identity `attn_k_norm` dropped; `token_embd.weight` 551 MiB stays on CPU via `-ot "token_embd.weight=CPU"`.
- **Drafter:** `models/dflash-Muse-Glimmer-1.5-30B-iq2ffn-q3k-q4sel-fr80k.gguf` (1.10 GiB): the `fr120k` drafter with its FR-Spec head cut to the 81,920 token rows most used in real gateway traffic, code and prose (rows copied bit-exact, `-120 MiB` VRAM). It still covers 98.7% of tokens the model actually emitted; the target verifies every draft, so the cut cannot change output.
- **Vision projector:** `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.0 GB, 100% AVX2/AVX-VNNI repacked `Q8_0` for fast 24-core CPU encoding; `mmproj-Q4_K_M` kept for `VISION=gpu`).
- **Runtime:** Patched `llama.cpp` from `local-glimmer` (PR #35153 + PR #35154 + local CUDA & speculative-tree patches):
  1. **Optimized `IQ2_XS` / `IQ2_XXS` / `IQ3_S` Tensor Core few-row MMQ (`mmq-few.cu`, `common-context.cuh`)**: persistent CUDA-graph-safe `src1_q` cache across consecutive matmuls. `IQ2_XS` and `IQ3_S` use the table decoders of `mmq-lut.cuh`, shared with the prompt kernel in `mmq-wide.cu`: each lane decodes whole grid entries, and the products of 128 values add up in integers. At a 1,500 MHz clock this cuts a 16-column `ffn_up` from 283 to 214 us, `ffn_down` from 179 to 104 us, and a whole draft round from 44.2 to 38.0 ms. The KL divergence to the previous kernel is 0.003.
  2. **Fused DFlash2 `k=2` dynamic group convolution (`fusion.cu`, `dflash2.cpp`)**: replaces 240 tiny `CONT/MUL/ADD/REPEAT/PAD` ops with 20 bit-exact fused CUDA kernels (`-1.2 ms/step`).
  3. **Batched 2D GPU sampling (`llama-graph.cpp`, `llama-sampler.cpp`)**: replaces 16 serial per-row `top_k/top_p/min_p/temp/dist` chains (~384 kernels) with ~22 parallel 2D ops (`-1.8 ms/step`, `tgt_decode` down to `29.96 ms/step`).
  4. **DFlash2 `DDTree` + `DForkTree` + Sequoia tree allocation + Unbiased Local Tree FSD (`speculative.cpp`, `server-context.cpp`)**: builds a 16-node Sequoia priority tree from DFlash2's `15×16` lattice with prompt n-gram re-anchoring and verifies all 16 nodes in one FlashAttention pass. Default `PROSE_MODE=smart` uses **Unbiased Local Tree FSD** (no depth-peeking bias toward repetitive clichés; 32K-token `<|start|>` lookback guaranteeing 100% auto-lossless inside even >1024-token `to=self` chain-of-thought, `to=commentary` agent summaries, code fences, `<atem:` tool calls, raw JSON `{`/`[` outputs, low-temperature `<=0.15` requests, all `SuffixDrafter`-copied nodes, and confident tokens `p_max >= 0.55`, with tightened `min_p=0.15 / top_p=0.82 / beta=5.0` plus a 1024-token 4-gram anti-loop guard), with `PROSE_MODE=lossless` (100% bit-exact) and `PROSE_MODE=fast` (per-step KL-budgeted typical acceptance) selectable via env var.
  5. **Shared-memory LUT `IQ2_XS`/`IQ2_XXS`/`IQ3_S` full-batch MMQ (`mmq.cuh`, `mmq-load-tiles.cuh`, `~1,275–1,310 tok/s` cold prefill and `1,134 tok/s` at 67K context), `mmq_few` `ncg=4` (up to 32 tokens), direct FR-Spec `d2t` top-k, DFlash2 row-0 skip (cuts 4-slot draft head/top-k/selector compute 25%), fused 5-op sandwich RMSNorm (`post_norm + res_add + pre_norm`), fused logit pre-scale+softcap, VMM OOM CUDA-graph eviction + 64 MiB headroom guard, Strata `SuffixDrafter v5` (6-gram + O(1) cursor + lazy JSON/diff Shadow SAM + numeric progression with strictly lossless bucketed `{16, 32, 64}` bursts up to `762 tok/s` on copy-edits), mixed prefill+decode interleaving (chunked 256-tok prefill + 3 isolated CUDA-graphed spec-tree steps), Shortest-Remaining-Prefill-First (SRPF) fair multi-slot scheduling, non-blocking async CPU vision encoding (`mtmd_batch_encode` on background thread so GPU slots never freeze during 24-core image encoding), reusable cross-slot system+tools prefix snapshots in RAM + NVMe `--cache-disk`, and `swa_bound` DFlash2 replay**.
  6. **Int8 tensor-core attention (`fattn-int8.cu`)**: requantizes the listed `q4_1`/`q8_0` K/V rows to int8 for each batch, and multiplies `Q*K` and `P*V` with the int8 tensor cores. It takes batches of more than 8 tokens. One layer with 65K rows takes 2.4 instead of 4.9 ms for 256 tokens. At 1,800 MHz the server reads tokens 57K-120K in 49.2 instead of 59.9 s, and a draft round at 120K takes 48.6 instead of 54.5 ms. The KL divergence to the `f16` kernel at 16K context (0.009-0.012) is as large as that of another `-ub`.
- **Settings:** 256K (`262,144`) unified context across 4 slots (`--parallel 4 --kv-unified`), **`q4_1` asymmetric global KV** (all 13 global layers at 256K), full `q8_0` K & V 4-slot SWA KV (all 39 SWA-2048 layers at 8-bit K & V with **`166 MiB` free idle headroom** + VMM OOM CUDA-graph eviction), Flash Attention on, `-b 512 -ub 256` (halves DFlash2's `dev_features` buffer, `-65 MiB`), simultaneous multi-slot `DFLASH2_TREE_MAX_NODES=16` (1-slot: `1×16=16` `mmq_few ncg=2`, bursting to `32` `mmq_few ncg=4` or `64` shared-LUT MMQ on exact `SuffixDrafter` copies; 2-slot: `2×8=16`; 3-slot: `3×8=24`; 4-slot: `4×4=16`), `--spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-sampling probabilistic`, `--backend-sampling`, stock Muse Glimmer sampling (`--temp 1.0 --top-p 0.95 --top-k 64`), **`--reasoning-preserve`** (preserves multi-turn interleaved `to=self` thinking + KV cache prefix continuity across `fx` tool loops), `--metrics`, `GGML_CUDA_GRAPH_OPT=1`, reasoning effort `medium` (`enable_thinking=false` supported via recipient priming).

## Quality vs speed budget

KL divergence against the `Q8_0` model on wikitext-2 (4 x 512-token chunks, CPU), lower is better:

| Target | GPU weights | Mean KLD | PPL / PPL(Q8_0) | Same top token |
| --- | ---: | ---: | ---: | ---: |
| previous `IQ2_S-fused` | 7,984 MiB | 0.367 | 1.37x | 77.6% |
| + `attn_qkv` `IQ3_S` on 22 layers | 8,150 MiB | 0.337 | 1.31x | 78.9% |
| **+ `ffn_down` `IQ3_S` on 9 more layers (live)** | 8,144 MiB | **0.335** | **1.30x** | **79.7%** |
| + `attn_qkv` `IQ3_S` on all 52 layers (does not fit) | 8,376 MiB | 0.320 | 1.29x | 79.2% |

**The drafter learns while it runs** (`--spec-draft-learn`, `--spec-draft-vocab-rows`). The 80K head is only a start: every token of a prompt or of the output that has no head row gets one from the `fr120k` file and replaces the least used row. A small online model also learns from the target probabilities which candidates the target takes, and that decides the shape of the 16-node tree. The learned state is in `.draft-learn/`. Delete the directory to start again.

**The drafter also knows the dice.** At temperature 1 the target draws each token at random, so a drafter that proposes the most likely token is often wrong even when it knows the exact probabilities. With learning on, the sampler takes the token with the highest `log(p) + noise(seed, position, token)` (Gumbel-max), and the drafter adds the same noise to its own guess. This draws exactly from `p`, so no text gets more or less likely. It replaces the fuzzy acceptance of `PROSE_MODE=smart` and `PROSE_MODE=fast`: set `DRAFT_LEARN=` to get that back.

The extra 160 MiB is paid for by the 80K drafter head (`-120 MiB`) and `-b 512` (`-65 MiB`), so 256K context, 4 slots and DFlash2 are unchanged.

## Why these choices

The RTX 4080 Laptop GPU has 11,877 MiB usable VRAM (~11,559 MiB free after Hyprland/Quickshell). Moving `token_embd.weight` (`551.1 MiB`, pure lookup) to CPU and trimming only DFlash2's unquantized `BF16` tensors (`-244.3 MiB`) reclaims **795.4 MiB** without touching any transformer weight or QAT drafter layer. Combined with `q4_0` global KV (`775.1 MiB` for 212K across the 13 global layers), `f16` SWA KV (`97.5 MiB`), and `-b 1024 -ub 256`, the full 212K stack—including DFlash2's 130 MiB on-GPU `dev_features` buffer—fits with **249 MiB free at idle** and **171 MiB free at 158K+ live context** (`0` allocation errors).

## Run

Installed as a persistent boot-time systemd user service (`~/.config/systemd/user/local-glimmer.service`, `Linger=yes`):

```sh
systemctl --user status local-glimmer
systemctl --user restart local-glimmer
systemctl --user stop local-glimmer
journalctl --user -u local-glimmer -f
```

Optional persistent overrides (e.g. `PROSE_MODE=fast` or `VISION=off`) can be placed in `service.env` and applied with `systemctl --user restart local-glimmer`.

Manual start/stop (automatically delegates to / guards against the systemd service):

```sh
tools/glimmer start            # 256K context + CPU vision (Q8_0, 24 threads) + DFlash2 on 127.0.0.1:8001
tools/glimmer stop
```

Modes & overrides:

```sh
PROSE_MODE=smart tools/glimmer start            # default: unbiased local Tree FSD (auto-lossless on code/tools/confident tokens)
PROSE_MODE=lossless tools/glimmer start         # 100% mathematically bit-exact speculative tree
PROSE_MODE=fast tools/glimmer start             # per-step KL-budgeted typical acceptance (135-155 tok/s expository prose)
VISION=off tools/glimmer start                  # text only, same fast DFlash2 tree path
VISION=cpu tools/glimmer start                  # default: Q8_0 vision on 24 CPU threads, DFlash2 tree on GPU
VISION=gpu tools/glimmer start                  # Q4_K_M vision on GPU, no DFlash2
DFLASH2_TREE_MAX_NODES=0 tools/glimmer start    # disable speculative tree (linear DFlash2)
DRAFT=off tools/glimmer start                   # no drafter: slower decode, saves the drafter's VRAM
DRAFT_LEARN= tools/glimmer start                # fixed drafter that does not learn
KV_GLOBAL=q4_1 tools/glimmer start              # slightly higher global KV precision
OFFLOAD_LAYERS=1 tools/glimmer start            # move the last target layers to the CPU when VRAM is short
IMAGE_MAX_TOKENS=256 tools/glimmer start        # faster CPU vision at lower detail
```

Recommended host OS settings (run once with sudo after reboot if not persisted):

```sh
sudo systemctl enable --now nvidia-persistenced
echo max-power | sudo tee /sys/firmware/acpi/platform_profile
```

## Benchmarks (212K Context, RTX 4080 Laptop 12 GB)

Baseline (`64K`, unpatched `llama.cpp`, linear greedy draft, CPU sampling) vs optimized (`212K`, `IQ2_XS/IQ3_S` warp-shuffle + SMEM LUT + K-aware `mmq_few`, `DFLASH2_TREE_MAX_NODES=16` `DDTree` + `DForkTree`, `--backend-sampling`, `dflash-slim`, `mmproj-Q8_0` 24-core):

| Workload | Old 64K Baseline | New 212K (`smart` / `fast`) | Notes |
| --- | ---: | ---: | --- |
| Target verify (`llama-bench pp16`) | 355 tok/s | **567.5 tok/s** (`28.2 ms`) | `+60%` pure lossless kernel + weight-fusion speedup |
| Live decode step (`pp16 + draft + sample`) | 58.4 ms | **35.7–36.8 ms/step** | `-38%` step latency on 100% unpruned 30B |
| Short code (`temp=1.0`) | 68.5 tok/s | **274.5 tok/s** | `9.48 tok/step` @ `34.4 ms/step`, auto-lossless |
| Code edit / refactor (`temp=0.6`) | — | **196.5–217.5 tok/s** | `7.5–8.9 tok/step`, auto-lossless |
| Logic / Math / Coding (`bench_iq.py`) | — | **157–269 tok/s** | Verified passing `LRUCache`, `$0.05`, `47 days`, `2 - 5/e` |
| Prose (512 tok, `temp=1.0`, `smart`) | 46.9 tok/s | **82–108 tok/s** | `u4c = 0.99–1.00`, vivid & loop-free (`60–71 tok/s` 100% lossless) |
| Prose (512 tok, `temp=1.0`, `fast`) | 46.9 tok/s | **127–152 tok/s** | Per-step KL-budgeted typical acceptance (expository prose up to `151.6 tok/s`) |
| 174K-token needle recall | — | **768.2 tok/s pp / 108.2 tok/s tg** | Exact `GLIMMER-OMEGA-9472` recalled, `0` OOM (`11,412 / 12,282 MiB`) |
| Vision 512×512 / 1080p (CPU) | 12.7 s / 38.2 s | **9.18 s / 25.63 s** | `Q8_0` 24-thread CPU vision, `fx --image` verified |

## Connect with `fx` (256K + Autocompact)

Merge [`fx-settings.example.json`](fx-settings.example.json) into `~/.fx/settings.json` (sets `context_window: 262144` and `auto_compact_percent: 80`). For remote machines (e.g. a MacBook), tunnel port 8001 over SSH so `fx` sees loopback HTTP:

```sh
ssh -fN -L 8001:127.0.0.1:8001 user@legion
```

Then verify:

```sh
fx provider glimmer
fx status --json
fx ask "Reply with exactly: READY"
fx ask --image screenshot.png "What is in this screenshot?"
```

Verified end-to-end with `fx` v0.0.21 against the live 212K server: parallel tool calls, prompt KV caching (`cache_read_tokens`), `--image` vision, and automatic context compaction (`FX_AUTO_COMPACT_PERCENT` shrinking a 24.7K-token session into a compact summary while preserving pre-compaction facts across resumed turns).

## Persistent mode

Persistent mode lets the model work on one task for up to 24 hours. Tell it what to do and when to stop, such as "fix the flaky tests for 2 hours, or until they all pass". It adds work and does not make replies faster.

Select it with `"reasoning_effort": "persistent"` (or `"reasoning": {"effort": "persistent"}`) on `POST /v1/chat/completions`. It works directly and through `ai.raygen.dev`, for `fx` or any OpenAI client.

- The server gives the model 3 built-in tools that the client never sees, and runs them itself. `glimmer_time` returns the current time, the start time, the elapsed and remaining seconds, and the deadline. `glimmer_set_budget` records the work time the user gave ("you have 2 hours" becomes 7,200 s). `glimmer_done` ends the task with the final answer.
- While work budget remains, the server refuses `glimmer_done` and does not end the task on a plain answer. It tells the model how many minutes remain and to keep improving and checking the result. A prompt with no time budget can finish as soon as the model is done. A pass that does no work (it only reads the clock, or tries to finish while budget remains) keeps just the latest such exchange in the context, and after 2 of them in a row the server waits up to 5 minutes before the next pass. A pass the server cannot parse is retried with a nudge, up to 3 times in a row.
- The client's own tools work as usual. When the model calls one, the request ends with `finish_reason: "tool_calls"`. The next request in the same session keeps the same start time and deadline. The server finds the session from `x-agent-run-id`, `x-session-id` or `x-session-affinity`. Without these headers (`fx` sends none), it uses the user messages of the current task, so the clock and the budget survive a history compaction.
- A user message after a finished answer starts a new task with a new clock and no budget. A message sent while the model works through tool calls keeps the clock. Clocks are in memory. After a server restart, the next request reads the budget from the task message again and counts it from that moment.
- Each pass runs at the highest reasoning effort (`xhigh`). The reasoning streams live as `reasoning_content`. Send it back with the assistant message, as `fx` does, so the model remembers why it did each step.
- When the model repeats a tool step and gets the same result (3 times, or 2 times with the same reasoning), the server adds a note to that tool result: do not make this call again, take a new step or finish. The `duration_ms` that `fx` adds to each result is ignored. The note does not block the call.
- When the model answers in plain text, the server asks it once to check the answer and to keep working if the task or the time limit is not done. The draft text of an earlier pass also streams as `reasoning_content`. The final answer streams as `content`.
- The hard deadline is 24 hours from the task start. Set a shorter one with `glimmer_duration_seconds`. At the deadline, the model gets 1 last pass, without tools, to give its answer.
- `max_tokens` (or `max_completion_tokens`) limits each pass. The default is 8,192 tokens. Each pass is also clamped to the room left in the slot. The finish chunk has `glimmer_persistent` with the clock, the end reason and the pass count. `usage.prompt_tokens` is the context size of the last pass, which clients use to decide when to compact. `glimmer_persistent.total_prompt_tokens` is the sum over all passes.
- A request stops when the client disconnects, so a Ctrl-C in `fx` frees the slot. To make a streamed request survive a dropped connection, send `X-Conversation-Id: glimmer-persistent-` plus 32 random lowercase hex digits, then resume with `GET /v1/stream?conv_id=ID&from=BYTES` or stop with `DELETE /v1/stream?conv_id=ID`. Through the gateway, add `&model=muse-glimmer-1.5-30b-uncensored`.
- The server runs as many Persistent requests at the same time as it has slots (`--parallel`), and returns HTTP 503 when all of them are busy. Persistent mode needs a server without idle sleep.

For `fx`, add the level to the model's `reasoning_efforts` (the example settings file has it), then use `fx --effort persistent`. A level can also set a shorter cap, for example `"persistent-2h": { "reasoning_effort": "persistent", "glimmer_duration_seconds": 7200 }`. Long `fx ask` runs need a large `--timeout`.

## Files

- `models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf` (active fused target)
- `models/dflash-Muse-Glimmer-1.5-30B-iq2ffn-q3k-q4sel-fr80k.gguf` (active drafter, 80K FR-Spec head)
- `models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fused.gguf` and `models/dflash-Muse-Glimmer-1.5-30B-iq2ffn-q3k-q4sel-fr120k.gguf` (previous pair, for rollback: `MODEL=... DRAFT=... BATCH=1024` in `service.env`)
- `models/src/` (`Q8_0` source + imatrix used to build the target)
- `models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M-slim.gguf` (full-vocab Q4_K slim drafter)
- `models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (original Unsloth drafter)
- `models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (active CPU vision projector)
- `models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`VISION=gpu` projector)
- `llama.cpp/` - patched source, with its [MIT license](llama.cpp/LICENSE)
- `tools/glimmer` (launcher and tools), `fx-settings.example.json`
