#!/usr/bin/env bash
set -euo pipefail

# Run the installed copy from the dedicated runner checkout, never from the live service.
exec 9>"$(git rev-parse --git-path glimmer-sync.lock)"
flock -n 9 || exit 0
git fetch --prune --no-tags --no-recurse-submodules origin
if [[ $(git branch --show-current) != main ]]; then
  echo 'Skipped checkout: not on main.'
  exit 0
fi
target=$(git rev-parse --verify refs/remotes/origin/main)
if [[ $(git rev-parse HEAD) == "$target" ]]; then exit 0; fi
changes=$(git status --porcelain)
if [[ -n $changes ]]; then
  echo 'Skipped checkout: local changes.'
  exit 0
fi
if ! git merge-base --is-ancestor HEAD "$target"; then
  echo 'Cannot fast-forward main. Check local commits and remote history.' >&2
  exit 1
fi
git merge --ff-only --no-overwrite-ignore --no-stat "$target"
