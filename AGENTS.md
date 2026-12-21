# Glimmer agent guidance

Glimmer is a patched `llama.cpp` runtime with local model files on LEGION. The GitHub repository is the source for code and configuration. Model weights, `service.env`, logs, PID files and the prompt cache stay on LEGION and must not enter Git.

## Orb setup

- Amp runs `.agents/setup` for a fresh orb.
- `.agents/setup` builds the CPU-only server and runs the grammar and chat tests.
- `tools/check-cpu.sh` repeats the build and tests after a code change.
- The CPU checks do not test CUDA kernels, GPU memory, model output quality or throughput.
- Use `CMAKE_BUILD_PARALLEL_LEVEL=2` when an orb has limited memory.
- Keep generated files under `build/` or `.amp/in/`; `.gitignore` excludes them.

The patched runtime is under `llama.cpp/`. Read and follow `llama.cpp/AGENTS.md` for changes inside that directory. Keep the runtime and the Glimmer launchers in separate commits when they are independent.

## GitHub branches

Use `main` for the source that the runner may install. Use a feature branch for work that is not ready for the runner. Push only after the user approves the push. Do not rewrite `main` history.

## Runner synchronization

LEGION checks `lordbagel42/glimmer` every minute with `glimmer-sync.timer`. The timer runs the installed `/usr/local/libexec/glimmer-sync`, which is a copy of `tools/sync-runner.sh`.

The sync script:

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

The live service uses `/home/raygen/Projects/local-glimmer`, not the GitHub checkout. Never restart it as part of an orb setup or a source sync. GPU builds and performance checks require a separate worktree or an explicit user request; they must not use the live service's model files or port by accident.

The `systemd/` files document both the sync timer and the live service. Installing or changing system units affects LEGION outside the repository and requires explicit user approval.
