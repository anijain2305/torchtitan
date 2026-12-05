#!/bin/bash
# usage: run.sh <tag> <gpu> [env vars...]
tag=$1; gpu=$2; shift 2
cd ~/local/torchtitan-dryrun
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
export PYTHONPATH=$HOME/local/torchtitan/scripts/memory_study/dryrun_64k:. TT_ROOT=$HOME/local/torchtitan-dryrun
env "$@" NGPU=512 LOCAL_RANK=0 ${PY:-$HOME/.conda/envs/kimi_study/bin/python} -m torchtitan.train \
  --module kimi_k3_64k_dryrun --config kimi_k3_64k_dryrun --comm-backend fake > /tmp/dryrun64k/$tag.log 2>&1 &
pid=$!
echo $pid > /tmp/dryrun64k/$tag.pid
peak=0
while kill -0 $pid 2>/dev/null; do
  r=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  echo "$(date +%T) rss_kb=$r peak_kb=$peak" >> /tmp/dryrun64k/$tag.rss
  sleep 2
done
wait $pid; echo "exit $? peak_rss_gib=$(echo "scale=1; $peak/1048576" | bc)" >> /tmp/dryrun64k/$tag.rss
