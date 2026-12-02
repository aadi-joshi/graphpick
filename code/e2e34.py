"""Aggregate repeated end-to-end runs (vLLM 0.34): per (gpu, config, set) metrics,
paired by repetition against the vLLM default, with 95% t-intervals (n = 3).
Run from the analysis box: python e2e34.py <root> ...  (root contains rep/ logs/ sets/)."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Turns the raw end-to-end runs (serve_replay2.py outputs, 3 repetitions per set) into
# the paper's main RESULTS TABLE (res34/tab_e2e34.tex) and res34/e2e34.json.
# For every configuration and capture set it reports the % change versus vLLM's default:
#   GPU time (graph-eligible steps and all steps), throughput, TPOT, TTFT, KV capacity.
# "Paired": repetition r of a set is compared with repetition r of the default.
# 95% confidence interval = mean +- t * (standard deviation / sqrt(n)), with n = 3 runs.
# =============================================================================
import glob, json, os, re, sys
import numpy as np

# Student-t values for a 95% confidence interval, indexed by the number of runs n
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


# Reads vLLM's text log of one run and extracts: graph capture time and memory,
# KV cache size (in tokens), torch.compile time, and engine start-up time.
# Also used by startup34.py.
def parse_log(path):
    out = dict(cap_s=None, cap_gib=None, kv_tokens=None, compile_s=None, init_engine_s=None)
    if not os.path.exists(path):
        return out
    t = open(path, errors="ignore").read()
    m = re.findall(r"Graph capturing finished in ([0-9.]+) secs, took ([0-9.]+) GiB", t)
    if m:
        # with a pinned KV size vLLM captures twice (after the override); report the total
        # capture time and the first (full) graph-memory figure
        out["cap_s"], out["cap_gib"] = sum(float(x[0]) for x in m), float(m[0][1])
        out["ncapture"] = len(m)
    m = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", t)
    if m:
        out["kv_tokens"] = int(m[-1].replace(",", ""))
    m = re.findall(r"torch.compile took ([0-9.]+) s in total", t)
    if m:
        out["compile_s"] = float(m[-1])
    m = re.findall(r"init engine .* took ([0-9.]+) s", t)
    if m:
        out["init_engine_s"] = float(m[-1])
    return out


# Metrics of ONE run: total GPU seconds (all steps, decode steps, other steps),
# throughput, TPOT, TTFT, start-up time, number of graphs (K = decode + prefill), ...
# Steps are stored as (tokens, padded size, requests, full-graph flag, GPU ms).
def run_metrics(path, logpath):
    d = json.load(open(path))
    steps = d["steps"]
    dec = [s for s in steps if s[0] == s[2]]          # uniform decode (tokens == requests)
    mix = [s for s in steps if s[0] != s[2]]
    r = dict(K=len(d["dsizes"]) + len(d["psizes"]) if not d.get("eager") else 0,
             kd=len(d["dsizes"]), kp=len(d["psizes"]),
             gpu_s=sum(s[4] for s in steps) / 1e3, gpu_dec_s=sum(s[4] for s in dec) / 1e3,
             gpu_mix_s=sum(s[4] for s in mix) / 1e3,
             thr=d["throughput"], tpot=d["mean_tpot"] * 1e3, p99_tpot=d["p99_tpot"] * 1e3,
             ttft=d["mean_ttft"], p99_ttft=d["p99_ttft"], lat=d["mean_lat"], init_s=d["init_s"],
             blocks=d["num_gpu_blocks"], nsteps=d["nsteps"], makespan=d["makespan"],
             dec_steps=len(dec), mean_dec_batch=float(np.mean([s[0] for s in dec])) if dec else 0.0,
             pmax=max(d["psizes"]) if d["psizes"] else 0,
             _steps=[(s[0], s[2], s[4]) for s in steps])
    r.update(parse_log(logpath))
    return r


# "Graph-eligible" GPU time: only the steps a capture set can change (steps small enough
# to run on a graph). Our primary speed metric, because the other steps are identical.
def elig(run, th):
    """GPU s on steps a capture set can affect: decode steps and token-keyed steps <= th."""
    return sum(ms for nt, nr, ms in run["_steps"] if nt == nr or nt <= th) / 1e3


METRICS = ["gpu_s", "gpu_dec_s", "gpu_mix_s", "thr", "tpot", "p99_tpot", "ttft", "p99_ttft", "init_s",
           "cap_s", "cap_gib", "kv_tokens", "blocks"]


# Collects every run file under <root>/rep (named <gpu>_<config>_eval_<set>_r<rep>.json),
# groups them by configuration and set, and computes mean change vs the default + 95% CI.
def aggregate(root):
    G = os.path.basename(os.path.normpath(root))
    runs = {}
    for f in glob.glob(os.path.join(root, "rep", "*_eval_*_r*.json")):
        m = re.match(r"(.+)_([A-Z])_eval_(.+)_r(\d+)\.json", os.path.basename(f))
        if not m:
            continue
        gpu, cfg, name, rep = m.group(1), m.group(2), m.group(3), int(m.group(4))
        log = os.path.join(root, "logs", "rep_" + os.path.basename(f)[:-5] + ".log")
        try:
            runs.setdefault((gpu, cfg), {}).setdefault(name, {})[rep] = run_metrics(f, log)
        except Exception as ex:
            print("skip", f, ex)
    out = []
    for (gpu, cfg), sets in sorted(runs.items()):
        if "default" not in sets:
            continue
        D = sets["default"]
        for name, reps in sets.items():
            row = dict(gpu=gpu, cfg=cfg, set=name, n=len(reps), K=reps[min(reps)]["K"],
                       kd=reps[min(reps)]["kd"], kp=reps[min(reps)]["kp"])
            for k in METRICS:
                vals = [reps[r][k] for r in reps if reps[r].get(k) is not None]
                row[k] = float(np.mean(vals)) if vals else None
                # relative change of this set vs the default, repetition by repetition
                rel = [reps[r][k] / D[r][k] - 1 for r in reps
                       if r in D and reps[r].get(k) is not None and D[r].get(k)]
                if rel:
                    # mean change and half-width of its 95% confidence interval
                    mu = float(np.mean(rel))
                    hw = float(T95.get(len(rel), 2.0) * np.std(rel, ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None
                    row["rel_" + k], row["ci_" + k] = mu, hw
            # graph-eligible GPU time: threshold = larger ceiling of the pair (at least 512)
            rel = []
            for r in reps:
                if r in D:
                    th = max(512, reps[r]["pmax"], D[r]["pmax"])
                    rel.append(elig(reps[r], th) / elig(D[r], th) - 1)
            if rel:
                row["elig_s"] = float(np.mean([elig(reps[r], max(512, reps[r]["pmax"])) for r in reps]))
                row["rel_elig_s"] = float(np.mean(rel))
                row["ci_elig_s"] = float(T95.get(len(rel), 2.0) * np.std(rel, ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None
            out.append(row)
    return out


# Writes the results as a LaTeX table for the paper (Table "e2e34").
def latex_table(rows, path="res34/tab_e2e34.tex"):
    """full-width table: per config, every set, mean change vs default with 95% CI."""
    order = ["default", "gp12", "gp24", "gp_priced", "uniform12", "pow2", "eager"]
    SN = {"default": "vLLM default", "gp12": r"\sysname-12", "gp24": r"\sysname-24",
          "gp_priced": r"\sysname-priced", "uniform12": "uniform-12", "pow2": "powers of two",
          "eager": "no graphs"}
    CFG = {"A": "Qwen3-0.6B / Azure-conv", "B": "Qwen3-0.6B / BurstGPT", "C": "Qwen3-4B / Azure-code",
           "D": "Qwen3-8B / Azure-conv (KV sized by vLLM)", "E": "Qwen3-1.7B / Azure-conv",
           "M": "Qwen3-8B / Azure-conv (KV budget = fixed reserve $-$ graph memory)", "F": "Qwen3-0.6B / Azure-conv, light load"}

    def pm(r, k, scale=100.0, fmt="%+.1f"):
        if r.get("rel_" + k) is None:
            return "--"
        s = fmt % (scale * r["rel_" + k])
        if r.get("ci_" + k) is not None and r["set"] != "default":
            s += r"{\tiny$\pm$%.1f}" % (scale * r["ci_" + k])
        return s
    L = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r"Capture set & $K$ (d+p) & $\Delta$GPU, graph steps & $\Delta$GPU, all & $\Delta$thr. & $\Delta$TPOT & $\Delta$TTFT & KV (k tok.)\\",
         r"\midrule"]
    for (g, c) in sorted({(r["gpu"], r["cfg"]) for r in rows if r["cfg"] != "D"}):
        L.append(r"\multicolumn{8}{@{}l}{\textbf{%s / %s}}\\" % (g.upper(), CFG.get(c, c)))
        for s in order:
            r = next((x for x in rows if x["gpu"] == g and x["cfg"] == c and x["set"] == s), None)
            if r is None:
                continue
            kk = "0" if s == "eager" else "%d (%d+%d)" % (r["K"], r["kd"], r["kp"])
            L.append(r"\quad %s & %s & %s & %s & %s & %s & %s & %s\\" % (
                SN[s], kk, pm(r, "elig_s"), pm(r, "gpu_s"), pm(r, "thr"), pm(r, "tpot"), pm(r, "ttft"),
                "--" if r.get("kv_tokens") is None else "%.1f" % (r["kv_tokens"] / 1e3)))
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(path, "w").write("\n".join(L))
    return L

# usage: python e2e34.py l4 t4   (each folder = one GPU's results)
if __name__ == "__main__":
    allrows = []
    for root in sys.argv[1:]:
        allrows += aggregate(root)
    os.makedirs("res34", exist_ok=True)
    json.dump(allrows, open("res34/e2e34.json", "w"), indent=1)
    latex_table(allrows)
    order = ["default", "gp12", "gp24", "gp_priced", "uniform12", "pow2", "eager"]
    for r in sorted(allrows, key=lambda r: (r["gpu"], r["cfg"], order.index(r["set"]) if r["set"] in order else 99)):
        f = lambda k: ("%+6.2f%%±%4.2f" % (100 * r["rel_" + k], 100 * (r["ci_" + k] or 0))) if r.get("rel_" + k) is not None else "   --   "
        print(f"{r['gpu']} {r['cfg']} {r['set']:10s} n={r['n']} K={r['K']:3d}({r['kd']}+{r['kp']}) "
              f"elig {f('elig_s')} gpu {f('gpu_s')} dec {f('gpu_dec_s')} thr {f('thr')} tpot {f('tpot')} p99tpot {f('p99_tpot')} "
              f"ttft {f('ttft')} cap={r['cap_s']}s/{r['cap_gib']}GiB kv={r['kv_tokens']} init={r['init_s']:.1f}")

