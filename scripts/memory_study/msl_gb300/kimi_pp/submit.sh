#!/bin/bash
# Usage: [CONFIGS="name1 name2"] kimi_pp/submit.sh <num_hosts> [--dryrun]
# Kimi K3 PP runs on the MSL GB300 tenant: real pipeline stages (one per GPU),
# fake SPMD axes (real_pp_fake_spmd). Packs the msl_titan env with this branch's
# torchtitan tree, the memory-study harness, and the study's pure-Python
# packages (dist_moe, torch_remat, attn_gym; first on PYTHONPATH in the job).
H=$(cd "$(dirname "$0")" && pwd); M=$(dirname "$H"); T=$(cd "$M/../../.." && pwd)
eval "$(conda shell.bash hook)"
conda activate msl_titan && echo "ACTIVE $CONDA_PREFIX" || exit 3
[ "$CONDA_PREFIX" = $HOME/.conda/envs/msl_titan ] || { echo "wrong env $CONDA_PREFIX"; exit 4; }
W=$CONDA_PREFIX/msl_ws
rm -rf $W && mkdir -p $W/titan/tests $W/titan/scripts/memory_study $W/pylib || exit 5
cp $H/*.sh $H/*.py $H/configs.txt $W/ && cp ~/local/offload_design/mast/jobs/{gpu_env.sh,raw_sh_env.py,triton_preflight.py} $W/ \
  && cp -r $T/torchtitan $T/torchtitan_recipes $W/titan/ && cp -r $T/tests/assets $W/titan/tests/ \
  && cp $T/scripts/memory_study/{kimi_k3_remat_regions.py,kimi_k3_fake_configs.py,kimi_k3_step_breakdown.py} $W/titan/scripts/memory_study/ \
  && mkdir -p $W/titan/outputs && cp -r $T/outputs/synthetic $W/titan/outputs/ \
  && cp -r $HOME/local/dist_moe/dist_moe $HOME/local/torch_remat-src/torch_remat \
           $HOME/.conda/envs/kimi_study/lib/python3.12/site-packages/attn_gym $W/pylib/ \
  && find $W -name __pycache__ -prune -exec rm -rf {} + || exit 6
SA="hpcIdentity=pytorch_distributed,hpcClusterUuid=MastGenAICluster,rmAttribution=msl_infra_pytorch_dct,hpcJobOncall=pytorch_distributed,localityConstraints=region;ofn,jobPriority=LOW,conda_fbpkg_name=metaconda_demo,activate_conda=True,workspace_dir=/packages/metaconda_demo/conda/msl_ws"
cd $W
torchx run $2 --scheduler msl_conda --scheduler_args "$SA" $W/raw_sh_env.py:raw_sh_env --num_replicas $1 \
  --env "DISABLE_OILFS=1${CONFIGS:+,CONFIGS=$CONFIGS}${PROF:+,PROF=$PROF}" --script "bash run_kimi_pp.sh"
