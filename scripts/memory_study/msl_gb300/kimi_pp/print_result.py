"""Print one rank's result as a single 'KIMIPP <json>' line: the step
breakdown of its trace (kimi_k3_step_breakdown), the trace's whole span, and the
rank's logged peak memory and throughput per step.

Usage: print_result.py NAME LOGICAL_RANK TRACE NODE_RANK LOGDIR PP_DEGREE
Trace files are named by logical rank (PP rank x 512 / PP); torchrun's
--log-dir keeps one directory per local rank (PP rank - 4 x node rank)."""
import glob, gzip, json, re, subprocess, sys

name, rank, trace, node, logdir, pp = sys.argv[1:7]
rank, node, pp = int(rank), int(node), int(pp)
local = rank // (512 // pp) - 4 * node
out = f"/tmp/bd_{name}_{rank}.json"
subprocess.run([sys.executable, "scripts/memory_study/kimi_k3_step_breakdown.py", trace, "--out", out],
               check=True, capture_output=True)
res = json.load(open(out))
t = json.load(gzip.open(trace, "rt"))
ev = [e for e in t["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"]
res["trace_span_s"] = (max(e["ts"] + e["dur"] for e in ev) - min(e["ts"] for e in ev)) / 1e6
txt = ""
for f in glob.glob(f"{logdir}/*/attempt_*/{local}/*.log"):
    txt += re.sub(r"\x1b\[[0-9;]*m", "", open(f, errors="replace").read())
res["peak_memory_gib"] = [float(x) for x in re.findall(r"memory: ([0-9.]+)GiB", txt)]
res["tps"] = [int(x.replace(",", "")) for x in re.findall(r"tps: ([0-9,]+)", txt)]
# step time from the unprofiled steps after the first (the profiled last step runs
# about 2x slower); 32,768 tokens per GPU per step
timed = res["tps"][1:-1]
res["step_s_unprofiled"] = [32768 / x for x in timed]
res.update(name=name, logical_rank=rank, pp_rank=rank // (512 // pp), node=node, local_rank=local)
print("KIMIPP " + json.dumps(res))
