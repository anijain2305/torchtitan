#!/usr/bin/bash
# Usage: run.sh <log> [ENV=VAL ...]; runs the one-GPU proxy from a TorchTitan
# checkout ($TITAN) with the python in $PY.
set -e
log=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
cd "${TITAN:?set TITAN to a torchtitan checkout}"
env "$@" NCCL_DEBUG=WARN PYTHONPATH="$PWD:$here${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
  PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF-expandable_segments:True}" \
  "${PY:-python}" -m torch.distributed.run --nproc_per_node=1 \
  --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
  -m torchtitan.train --module ramp_recipe --config kimi_k3_offload_ramp > "$log" 2>&1
