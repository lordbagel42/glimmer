# Glimmer agent guidance

Glimmer is a patched `llama.cpp` runtime with local model files on LEGION. The GitHub repository is the source for code and configuration. Model weights, `service.env`, logs, PID files and the prompt cache stay on LEGION and must not enter Git.

## Standing approval

Raygen approves all Glimmer work in advance. Do not ask him before you commit, push to `main`, build on the GPU, run tests, deploy, or restart the live service. This also covers the Glimmer systemd units and live service outages for tests. Test the change, ship it, and tell him the result.

Ask only before you rewrite `main` history, delete model files or other data that you cannot make again, or change systems outside Glimmer.

If another thread blocks you, solve it with that thread through `send_thread_message`. Do not send Raygen the question.

## Work locks

Many threads work on Glimmer at the same time. `tools/glimmer lock` shows who works on what. The locks are in [`locks.json` on the `locks` branch](https://github.com/lordbagel42/glimmer/blob/locks/locks.json), so orbs and LEGION see the same file. Each lock has a link to the Amp thread and one sentence about the work. Change the file only with the tool.

```sh
tools/glimmer lock status
tools/glimmer lock take legion "Benchmark the new IQ2_XS kernel" --minutes 30 --wait 20
tools/glimmer lock free legion
```

1. Run `status` before you start.
2. Take `legion` before you use the LEGION GPU, run a benchmark or a large build there, change `/home/raygen/Projects/local-glimmer`, or restart the live service. `tools/glimmer deploy` stops if you do not hold this lock.
3. Run each GPU command on LEGION, and each script that stops the live service, under `flock -o /tmp/glimmer-gpu.lock COMMAND`. Do this also when you hold `legion`: older scripts use only this file, and Linux frees it if the command stops. If the file does not exist, run `touch` and `chmod 666` on it.
4. Take a lock for the source area that you change, such as `cuda`, `server`, `speculative` or `chat`. Use the area name that `status` shows if one fits.
5. If another thread holds the lock, do other work or use `--wait`. Send a message to that thread if your work is short, urgent, or overlaps with its work. Agree on the order, or combine the 2 changes into 1 test and 1 deployment.
6. Run `take` again to renew the lock before it expires. The default is 60 minutes, and the maximum is 240 minutes.
7. Run `free` when the work is complete, and before you wait for a person. Leave the live service healthy before you free `legion`.

You can take an expired lock. First make sure that the work of the previous thread stopped. A push to `main` needs no lock: if Git rejects it, fetch, rebase your commits, run the tests again, and push.

Outside Amp, pass a name: `tools/glimmer lock --agent NAME take ...`.

## Orb setup

- Amp runs `.agents/setup` for a fresh orb.
- `.agents/setup` builds the CPU-only server and runs the grammar and chat tests.
- `tools/glimmer check` repeats the build and tests after a code change.
- The CPU checks do not test CUDA kernels, GPU memory, model output quality or throughput.
- Use `CMAKE_BUILD_PARALLEL_LEVEL=2` when an orb has limited memory.
- Keep generated files under `build/` or `.amp/in/`; `.gitignore` excludes them.

The patched runtime is under `llama.cpp/`. Read and follow `llama.cpp/AGENTS.md` for changes inside that directory. Keep the runtime and the Glimmer launchers in separate commits when they are independent.

## Tooling in Blood

The launcher and the tools are 1 program, `glimmer`, written in [Blood](https://blood-lang.org). The source is in `tools/src/`. `tools/glimmer` builds `build/glimmer` when the source changed, and runs it. It also installs the pinned Blood compiler in `~/.local/share`, and needs Clang 16 or newer.

After a change, run these commands in `tools/`:

```sh
export PATH="$HOME/.local/share/blood-0.0.19:$PATH"
blood check && blood lint && blood test
```

Blood is pre-alpha, and each release can break the source. To change the version, edit `version` and `sha256` in `tools/glimmer`, run `blood pkg update`, and run the tests again. Read `share/skill/SKILL.md` in the compiler directory before you write Blood.

## GPU kernels in Blood

Blood has no GPU target. `tools/glimmer ptx PACKAGE ENTRY OUT` takes the LLVM IR that Blood writes for the host, changes it for the GPU, and compiles it to PTX with `llvm-link`, `opt` and `llc`. No CUDA toolkit is necessary. `cuda/` has the device functions (`src/device.blood`, `device.ll`), the host driver (`src/driver.blood`) and example kernels with a test against the CPU.

An orb can compile kernels but not run them. On LEGION, hold the `legion` lock and run:

```sh
mkdir -p build/cuda
tools/glimmer ptx cuda cuda.kernels.main build/cuda/kernels.ptx
(cd cuda && blood build cuda.main -o ../build/cuda/cuda-check)
flock -o /tmp/glimmer-gpu.lock build/cuda/cuda-check build/cuda/kernels.ptx
```

Rules for a kernel:

- Mark it `@c_fn("name", signal_safe: true)`, add the name to `ffi.symbols`, and call it from the entry function.
- Do not allocate memory. The compiler stops and names what the GPU does not have.
- Pass records or slices to `cuda.Gpu` functions. Blood refuses a `mut` array there.
- A failed bounds or overflow check stops the kernel, and CUDA reports an error on the host. The context of that process is then unusable.
- To add a device function, declare it in `device.blood` and define it in `device.ll`.

## GitHub branches

Use `main` for the source that the runner may install. Use a feature branch for work that is not ready for the runner. The `locks` branch holds only the work locks; do not merge or delete it. Push without a request for approval. Do not rewrite `main` history.

## Runner synchronization

LEGION checks `lordbagel42/glimmer` every minute with `glimmer-sync.timer`. The timer runs `/usr/local/libexec/glimmer sync`, which is an installed copy of `build/glimmer`.

The sync:

1. Fetches all remote branches with `git fetch --prune`.
2. Updates only the clean checkout at `/home/raygen/Projects/glimmer`.
3. Advances only when the checkout is on `main`.
4. Uses `git merge --ff-only`, so it never creates a merge commit.
5. Skips the update when the checkout has local changes.
6. Stops with an error when local and remote `main` history diverge.
7. Does not run incoming code, build the runtime, restart Glimmer, or modify `/home/raygen/Projects/local-glimmer`.

After pushing `main`, check the runner with:

```sh
git -C /home/raygen/Projects/glimmer status -sb
git -C /home/raygen/Projects/glimmer rev-parse HEAD
git -C /home/raygen/Projects/glimmer rev-parse origin/main
sudo systemctl status glimmer-sync.timer --no-pager
sudo journalctl -u glimmer-sync.service -n 20 --no-pager
```

The two commit IDs must match after a successful sync. If the timer skips the update, preserve the local changes and inspect the status before taking action. Do not reset, clean, force-push, or resolve divergent history automatically.

## Live service boundary

The live service uses `/home/raygen/Projects/local-glimmer`, not the GitHub checkout. Never restart it as part of an orb setup or a source sync. For a deployment or a test that needs an outage, take the `legion` lock first. Do GPU builds and performance checks in a separate worktree; they must not use the live service's model files or port by accident.

The `systemd/` files document both the sync timer and the live service. Installing or changing system units affects LEGION outside the repository and needs the `legion` lock.
