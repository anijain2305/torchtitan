# Closing Thoughts

We set out to pick a parallelism config for Kimi K3 on 512 GB300s without
holding the cluster. The answer: at 8K, interleaved PP 8 with `v = 4`; at 32K,
FSDP 512 without a split, where a step is a single microbatch.

A few lessons I will carry to the next model:

- **Memory comes first.** It narrows the field before any timing: what fits,
  and how much memory is left for remat and offload.
- **Hidden communication is not free.** Overlapped compute and collectives slow
  each other down, and that penalty decided FSDP's fate at 8K.
- **Count the NICs, not their speed.** Across NVL domains, a group's bandwidth
  is set by how many NICs it can use.
- **Finer pipelines are harder to balance.** PP 16 lost to PP 8 not because of
  smaller experts, but because six-layer stages cannot even out layers of
  unequal cost.
- **Model and infra shape each other.** Kimi K3's attention-residual blocks are
  what keep PP's hops cheap.

None of this needed the full cluster: one GPU with fake process groups, a few
small benchmarks across hosts, and a model to put them together. That is the
part I hope transfers: build the model early, check it against real runs, and
keep improving it alongside the training.

## Notes
