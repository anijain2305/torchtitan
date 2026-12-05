#!/usr/bin/bash
# Usage: scoped.sh <MemoryMax|infinity> <log> [ENV=VAL ...]
# Runs run.sh in a systemd user scope with a host memory limit and no swap
# (as in a container), and prints the scope's peak memory at the end.
lim=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
systemd-run --user --scope -q -p MemoryMax="$lim" -p MemorySwapMax=0 bash -c '
  cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
  "$0"/run.sh "$@"; rc=$?
  echo "$2 rc=$rc memory.peak=$(( $(cat $cg/memory.peak) >> 20 )) MiB events: $(tr "\n" " " < $cg/memory.events)"
' "$here" "$@"
