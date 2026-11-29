"""Collect a kimi_pp job's results: the 'KIMIPP <json>' lines in its stdout
(one per rank and run) into scripts/memory_study/bench/pp_sweep/<run>.json,
with the ranks sorted by PP rank.

Usage: python collect.py <job id, e.g. raw-sh-zwz06dqf> [<job id> ...]
"""
import collections, json, pathlib, subprocess, sys

out_dir = pathlib.Path(__file__).resolve().parents[2] / "bench" / "pp_sweep"
out_dir.mkdir(parents=True, exist_ok=True)
for job in sys.argv[1:]:
    log = subprocess.run(["torchx", "log", "--streams", "stdout", f"msl_conda://torchx/{job}"],
                         capture_output=True, text=True).stdout
    runs = collections.defaultdict(list)
    for line in log.splitlines():
        i = line.find("KIMIPP ")
        if i >= 0:
            r = json.loads(line[i + 7:])
            runs[r["name"]].append(r)
    for name, ranks in runs.items():
        ranks.sort(key=lambda r: r["pp_rank"])
        # runs without a trace (PROF unset) carry only step times: keep them apart
        # from the profiled runs' breakdowns
        p = out_dir / (f"{name}.json" if "fwd_bwd_busy_s" in ranks[0] else f"{name}_steps.json")
        p.write_text(json.dumps({"job": job, "ranks": ranks}, indent=1))
        print(name, len(ranks), "ranks ->", p)
        for r in ranks:
            if "fwd_bwd_busy_s" not in r:
                print(f"  pp rank {r['pp_rank']}: step times {[round(x, 1) for x in r.get('step_s_all', [])]} s")
                continue
            print(f"  pp rank {r['pp_rank']}: fwd+bwd busy {r['fwd_bwd_busy_s']:.2f} s, trace span {r['trace_span_s']:.2f} s, "
                  f"optimizer busy {r['optimizer_busy_s']:.2f} s, peak {max(r['peak_memory_gib'] or [0]):.1f} GiB")
    if not runs:
        print(job, "no KIMIPP lines; tail of stdout:")
        print("\n".join(log.splitlines()[-30:]))
