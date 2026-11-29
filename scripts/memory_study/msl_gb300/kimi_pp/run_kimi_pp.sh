# Runs each config of configs.txt (or $CONFIGS) as one PP job across all hosts
# (one real pipeline rank per GPU, SPMD axes fake), then prints each local
# rank's breakdown as one "KIMIPP <json>" line. Always exits 0: a non-master
# host exiting non-zero makes MAST abandon the job.
cd "$(dirname "$0")"; source ./gpu_env.sh
WS=$PWD; cd titan
export PYTHONPATH=$WS/pylib:$PWD:$PWD/scripts/memory_study:$PYTHONPATH PYTORCH_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
# Hops between hosts on InfiniBand (no multi-host NVLink). Hops between stages on
# one host stay on NVLink: forcing them through the NIC loopback
# (NCCL_P2P_DISABLE / NCCL_SHM_DISABLE) gave IBV_WC_RETRY_EXC_ERR completions,
# hangs and device-side asserts here (jobs raw-sh-xn79p4rj, raw-sh-rvvmxnxd).
export NCCL_MNNVL_ENABLE=0
export TRITON_LIBCUDA_PATH=/tmp/nvdrv LIBRARY_PATH=/tmp/nvdrv${LIBRARY_PATH:+:$LIBRARY_PATH}
BIN=$(dirname "$(command -v python)")
export CC=$BIN/aarch64-conda-linux-gnu-gcc CXX=$BIN/aarch64-conda-linux-gnu-g++
python -c "import torch, torch_remat, dist_moe, attn_gym; print('torch', torch.__version__, torch.cuda.device_count(), dist_moe.__file__)"
python $WS/triton_preflight.py > /dev/null 2>&1 || { echo "=== triton preflight failed on node $NODE_RANK"; exit 0; }
port=29700
names=${CONFIGS:-$(cut -d'|' -f1 $WS/configs.txt)}
for n in $names; do
  line=$(grep "^$n|" $WS/configs.txt); [ -z "$line" ] && { echo "=== unknown config $n"; continue; }
  IFS='|' read name seq cp tp graphs steps policy rec off slot sched v label <<< "$line"
  lps=""; [ "$v" -gt 1 ] && lps=3
  port=$((port + 1))
  env KIMI_K3_SEQ=$seq KIMI_K3_CP=$cp KIMI_K3_TP=$tp KIMI_K3_PP=$((NN * 4)) KIMI_K3_GRAPHS=$graphs \
    KIMI_K3_PP_SCHEDULE=$sched ${lps:+KIMI_K3_PP_LAYERS_PER_STAGE=$lps} KIMI_K3_INVENTORY_PLAIN=1 \
    KIMI_K3_INVENTORY_POLICY=$policy KIMI_K3_INVENTORY_RECOMPUTE="$rec" ${off:+KIMI_K3_INVENTORY_OFFLOAD="$off"} \
    ${slot:+KIMI_K3_INVENTORY_DM_SLOT=$slot} KIMI_K3_INVENTORY_LAYERS=93 KIMI_K3_INVENTORY_STEPS=$steps \
    ${PROF:+KIMI_K3_INVENTORY_PROFILE=$name} NGPU=512 \
    timeout 3000 torchrun --nnodes $NN --nproc-per-node 4 --node-rank $NODE_RANK --master-addr $MASTER --master-port $port \
      --log-dir /tmp/logs_$name --tee 3 -m torchtitan.train --module kimi_k3_remat_regions --config remat_generic \
      --comm-backend real_pp_fake_spmd > /tmp/run_$name.log 2>&1
  echo "=== $name exit $? node $NODE_RANK"
  sed 's/\x1b\[[0-9;]*m//g' /tmp/run_$name.log | grep -E "step: *[0-9]+ |OutOfMemory|Error|Traceback" | grep -v Warning | cut -c1-300 | tail -8
  sed 's/\x1b\[[0-9;]*m//g' /tmp/run_$name.log | grep -E -m6 -B2 -A6 "Assertion|device-side assert" | cut -c1-300
  for f in /tmp/logs_$name/*/attempt_*/*/stderr.log; do  # a crashed rank's native frames
    grep -q "Segfault encountered" $f && { echo "  segfault in $f"; grep -A12 "Segfault encountered" $f | grep -v _PyEval | head -8 | cut -c1-200; }
  done
  if [ -z "$PROF" ]; then
    for l in 0 1 2 3; do
      python $WS/print_result.py "$name" $(( (NODE_RANK * 4 + l) * 512 / (NN * 4) )) none "$NODE_RANK" /tmp/logs_$name $((NN * 4)) 2>&1 | tail -1
    done
  fi
  for tr in $(ls outputs/profiling/$name/iteration_*/rank*_trace.json.gz 2>/dev/null | sort -V); do
    r=$(basename $tr | sed 's/rank\([0-9]*\)_trace.json.gz/\1/')
    python $WS/print_result.py "$name" "$r" "$tr" "$NODE_RANK" /tmp/logs_$name $((NN * 4)) 2>&1 | tail -1
  done
done
exit 0
