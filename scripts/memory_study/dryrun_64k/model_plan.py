"""Print the playbook greedy's per-layer plan and memory-model parts for a
64K layout (run from the playbook repo root with PYTHONPATH=.)."""
import json
import sys
from pathlib import Path

from torchtitan.experiments.training_playbook.examples.kimi_k3 import (
    layer_greedy as G,
    memory_model as M,
)

GIB = 2**30
cp, tp = int(sys.argv[1]), int(sys.argv[2])
mem = M.MemConfig(seq_len=65536, global_tokens=33554432, pp=1, v=1, cp=cp, tp=tp, ep=64)
rk = G._ranking()
p = G.plan(rk.costs, G.configs(mem), mem, G.GreedyConfig())
parts = M.rank_peak(p.mem, 0, M.Coeffs())
print("fits", p.fits, "nmb", mem.num_microbatches, "local tokens", mem.local_tokens)
print({k: round(v / GIB, 2) for k, v in parts.items()})
print("non-pytorch GiB", M.non_pytorch_bytes(mem) / GIB)
print(G.summarize(p))
layers = [dict(core=lk.core, proj=lk.proj, ffn=lk.ffn, moe=lk.moe) for lk in p.mem.layers]
for i, l in enumerate(layers):
    print(i, "MLA" if i in M.MLA_LAYERS else "KDA", l)
json.dump(layers, open(Path(__file__).parent / f"plan_cp{cp}_tp{tp}.json", "w"), indent=0)
