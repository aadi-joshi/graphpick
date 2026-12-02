# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Cost vs number of graphs: DP against baselines.
"""Model-based frontier: predicted GPU time vs number of graphs, DP vs baselines."""
import glob, json, os, re, sys
import numpy as np
import cssel as C
import evaluate as E

N = E.NMAX


def thin_default(K):
    d = C.vllm_default(N)
    if K >= len(d):
        return d
    idx = np.unique(np.round(np.linspace(0, len(d) - 1, K)).astype(int))
    return [d[i] for i in idx]


def baseline_sets(mm, K):
    p_all = mm.comps[0][0] + (mm.comps[1][0] if len(mm.comps) > 1 else 0)
    inst = C.Instance(p_all, mm.comps[0][1], mm.comps[0][2])
    out = {
        "uniform": C.uniform(K, N),
        "geometric": C.geometric(K, N),
        "default-thinned": thin_default(K),
        "quantile": C.quantile_sets(inst, K, N),
        "Lloyd (BucketServe)": C.lloyd_buckets(inst, K, N),
        "top-K frequent": C.topk_frequent(inst, K, N),
    }
    return out


def analyse(prof, gpu, model, Ks=range(1, 52)):
    cur = E.load_curves(gpu, model)
    pd, pm, info = E.step_dist(prof)
    mm = E.make_multi(cur, pd, pm)
    ref = mm.cost(C.vllm_default(N))
    allbest = sum(float((p * (b + np.minimum.accumulate(c[::-1])[::-1])).sum()) for p, c, e, b in mm.comps)
    fr = mm.solve(max(Ks), return_all=True)
    res = dict(gpu=gpu, model=model, prof=os.path.basename(prof), ref=ref, lower=allbest / ref - 1,
               steps=info["steps"], K=list(Ks), dp=[], greedy=[], base={})
    greedy_S = []
    for K in Ks:
        v, S = fr[K - 1]
        res["dp"].append(v / ref - 1)
        res.setdefault("dp_ms_per_step", []).append(v / max(1, info["steps"]))
        greedy_S = mm.greedy_add(K, start=greedy_S)
        res["greedy"].append(mm.cost(greedy_S) / ref - 1)
        for name, S in baseline_sets(mm, K).items():
            res["base"].setdefault(name, []).append(mm.cost(S) / ref - 1)
    res["pow2"] = mm.cost(C.pow2(N)) / ref - 1
    res["sets"] = {K: fr[K - 1][1] for K in (4, 8, 10, 16, 51)}
    # smallest K whose predicted cost is <= default's
    ks = [K for K, v in zip(Ks, res["dp"]) if v <= 0]
    res["K_match_default"] = ks[0] if ks else None
    res["dp_at_51"] = res["dp"][-1]
    return res, mm


if __name__ == "__main__":
    out = []
    mms = {}
    for prof in sorted(glob.glob("rep/*_prof.json")):
        m = re.match(r"rep/(a10g|l4)_([a-z0-9]+)_(.+)_r([0-9.]+)_prof.json", prof)
        if not m:
            continue
        gpu, model, trace, rate = m.groups()
        r, mm = analyse(prof, gpu, model)
        r.update(trace=trace, rate=rate)
        out.append(r)
        mms[(gpu, model, trace)] = (mm, r)
        print(f"{gpu} {model} {trace} r{rate}: steps={r['steps']} K*={r['K_match_default']} "
              f"dp8={r['dp'][7]*100:.2f}% dp16={r['dp'][15]*100:.2f}% dp51={r['dp_at_51']*100:.2f}% "
              f"pow2={r['pow2']*100:.2f}% unif8={r['base']['uniform'][7]*100:.2f}% "
              f"greedy8={r['greedy'][7]*100:.2f}% lower={r['lower']*100:.2f}%")
    # cross-workload robustness: fit on one trace, evaluate on another (same gpu/model)
    cross = []
    for (g, m, t1), (mm1, r1) in mms.items():
        for (g2, m2, t2), (mm2, r2) in mms.items():
            if (g, m) != (g2, m2):
                continue
            for K in (8, 16):
                S = r1["sets"][K]
                own = r2["sets"][K]
                cross.append(dict(gpu=g, model=m, fit=t1, test=t2, K=K,
                                  rel_vs_default=mm2.cost(S) / mm2.cost(C.vllm_default(N)) - 1,
                                  regret_vs_own=mm2.cost(S) / mm2.cost(own) - 1))
    json.dump(dict(frontiers=out, cross=cross), open("res/pareto.json", "w"))
    for c in cross:
        if c["fit"] != c["test"]:
            print("cross", c)
