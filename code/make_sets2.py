"""Capture sets for one end-to-end configuration on vLLM >= 0.34 (split grids).

Reads the family curves of (gpu, model) and a profiling replay (default sets, trace
segment A), builds the decode (request-count) and prefill (token-count) CSS instances
with the measured padded-step model, and writes GraphPick sets and baselines.
"""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# This is the "OPTIMISE" step of the pipeline (Measure -> Profile -> OPTIMISE -> Deploy).
# Run once per experiment configuration (e.g. L4 GPU + Qwen3-0.6B):
#   1. load the measured cost curves (from profile_sweep2.py)
#   2. load the traffic histogram (from a serve_replay2.py profiling run)
#   3. run GraphPick (DP) for K = 12, K = 24, and the "priced" version
#   4. also build the baselines (vLLM default, uniform, powers of two)
#   5. save every set to a JSON file, which serve_replay2.py then deploys on vLLM
# Example output file: results34/l4/sets/l4_A.json
# =============================================================================
import argparse, json
import numpy as np
import cssel as C
import evaluate2 as E

# command-line options (which GPU/model, where the profile is, where to write the sets)
ap = argparse.ArgumentParser()
ap.add_argument("--gpu"); ap.add_argument("--model"); ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--profile"); ap.add_argument("--out")
ap.add_argument("--max-num-seqs", type=int, default=256); ap.add_argument("--max-batched", type=int, default=2048)
ap.add_argument("--tau-d", type=float, default=0.05)   # s of start-up per decode graph (FULL)
ap.add_argument("--tau-p", type=float, default=0.25)   # s of start-up per prefill graph (PIECEWISE, captured twice)
ap.add_argument("--life", type=float, default=3600.0)  # instance lifetime (s) for the priced set
a = ap.parse_args()

# R = largest decode size (max requests per step), T = largest prefill size (max tokens per step)
R, T = a.max_num_seqs, a.max_batched
# ---- step 1: load the measured curves -------------------------------------------
pref = f"res/{a.gpu}_{a.model}"
dex, _ = E.load_curve(f"{pref}_dec_exact_L{a.ctx}.json", "decode")    # decode, own graph per size
dpad, _ = E.load_curve(f"{pref}_dec_pad_L{a.ctx}.json", "decode")      # decode, padded to largest graph
pex, _ = E.load_curve(f"{pref}_pre_exact.json", "prefill")             # prefill, own graph per size
ppad, _ = E.load_curve(f"{pref}_pre_pad.json", "prefill")              # prefill, padded to largest graph
peag, _ = E.load_curve(f"{pref}_pre_eager.json", "prefill")            # prefill, no graph at all
# build the separable padded-cost model b(n) + d(s) for each list
dmodel = E.family_model(dex, dpad, None, R, smooth=True)    # isotonic g: no noise-chasing
pmodel = E.family_model(pex, ppad, peag, T, smooth=True)

# ---- step 2: the traffic histograms from the profiling replay -------------------
pd, pm, info = E.step_hist(a.profile, R, T)
prof = json.load(open(a.profile))
# total length of the profiling run (used to convert start-up time into a per-step price)
T_prof = max(prof["makespan"], 1e-6)
# sizes we are allowed to choose = sizes that were actually measured
dcand = np.array(sorted(k for k in dex if k <= R))
pcand = np.array(sorted(k for k in pex if k <= T))
# decode ceiling: generous cover of the largest observed decode batch (the remaining
# batches fall back to token-keyed graphs in vLLM 0.34, never to a wrong result)
obs = int(np.nonzero(pd)[0].max()) if pd.sum() else 1
need = min(R, int(np.ceil(1.5 * obs)))
dceil = int(dcand[dcand >= need][0]) if (dcand >= need).any() else int(dcand[-1])
# the two problem instances: fd = decode list, fp = prefill list
fd = E.family(pd, dmodel, cand=dcand)
fp = E.family(pm, pmodel, cand=pcand)

# ---- step 3: build all capture sets ---------------------------------------------
sets = {}
# baseline: vLLM's hand-written default (86 graphs)
dd, dp_ = E.vllm034_default(R, T)
sets["default"] = (dd, dp_)
# GraphPick with a budget of 12 and of 24 graphs in total
for K in (12, 24):
    (Sd, Sp), ks, _ = E.graphpick([fd, fp], K=K, ceilings=[dceil, None])
    sets[f"gp{K}"] = (Sd, Sp)
# GraphPick "priced": each graph costs its start-up time spread over the server's lifetime
lam = [1000.0 * a.tau_d * T_prof / a.life, 1000.0 * a.tau_p * T_prof / a.life]
(Sd, Sp), ks, vals = E.graphpick([fd, fp], lams=lam, ceilings=[dceil, None])
sets["gp_priced"] = (Sd, Sp)
# baseline: 6 evenly spaced sizes per list (12 in total)
u = lambda k, mx: sorted({max(1, round(mx * (i + 1) / k)) for i in range(k)})
sets["uniform12"] = (u(6, dceil), u(6, 512))
# baseline: powers of two
p2 = lambda mx: sorted({2 ** i for i in range(20) if 2 ** i <= mx} | {mx})
sets["pow2"] = (p2(R), p2(512))

# ---- step 4: predicted cost of every set, then save -----------------------------
out = {}
for name, (Sd, Sp) in sets.items():
    # predicted average GPU time per step with this set (from the cost model)
    pred = fd.cost(Sd) + fp.cost(Sp)
    out[name] = dict(dsizes=list(map(int, Sd)), psizes=list(map(int, Sp)), K=len(Sd) + len(Sp), pred_ms=pred)
# predictions relative to vLLM's default (e.g. -0.02 = 2% faster predicted)
ref = out["default"]["pred_ms"]
for v in out.values():
    v["pred_rel"] = v["pred_ms"] / ref - 1
out["_info"] = dict(info, decode_ceiling=dceil, max_obs_decode=obs, T_prof=T_prof, lam=lam,
                    eager_pred_ms=fd.cost([]) + fp.cost([]))
json.dump(out, open(a.out, "w"), indent=1)
# print a short summary of every set
for k, v in out.items():
    if not k.startswith("_"):
        print(f"{k:10s} K={v['K']:3d} pred={v['pred_rel']*100:+6.2f}%  D={v['dsizes'][:14]}  P={v['psizes'][:14]}")
print(out["_info"])
