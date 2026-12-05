#!/bin/bash
# usage: run_real.sh <tag> [VAR=value ...]   (4 local GPUs, real NCCL)
tag=$1; shift
mkdir -p /tmp/distmoe_mem
cd ~/local/torchtitan-dryrun
export PYTHONPATH=$HOME/local/torchtitan/scripts/memory_study/distmoe_memory:$HOME/local/torchtitan/scripts/memory_study/dryrun_64k:. TT_ROOT=$HOME/local/torchtitan-dryrun
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT}
env "$@" timeout 1200 ${PY:-$HOME/.conda/envs/kimi_study/bin/python} -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m torchtitan.train --module kimi_k3_debug_real --config kimi_k3_debug_real > /tmp/distmoe_mem/$tag.log 2>&1
echo "exit $?"
grep -o "DRYRUN_MEM.*" /tmp/distmoe_mem/$tag.log | head -8
echo "NCCL communicators initialized (all ranks): $(grep -c 'Init COMPLETE' /tmp/distmoe_mem/$tag.log)"
