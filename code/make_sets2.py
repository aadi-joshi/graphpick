"""Capture sets for one end-to-end configuration on vLLM >= 0.34 (split grids).

Reads the family curves of (gpu, model) and a profiling replay (default sets, trace
segment A), builds the decode (request-count) and prefill (token-count) CSS instances
with the measured padded-step model, and writes GraphPick sets and baselines.
"""
import argparse, json
import numpy as np
import cssel as C
import evaluate2 as E

ap = argparse.ArgumentParser()
ap.add_argument("--gpu"); ap.add_argument("--model"); ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--profile"); ap.add_argument("--out")
ap.add_argument("--max-num-seqs", type=int, default=256); ap.add_argument("--max-batched", type=int, default=2048)
ap.add_argument("--tau-d", type=float, default=0.05)   # s of start-up per decode graph (FULL)
ap.add_argument("--tau-p", type=float, default=0.25)   # s of start-up per prefill graph (PIECEWISE, captured twice)
ap.add_argument("--life", type=float, default=3600.0)  # instance lifetime (s) for the priced set
a = ap.parse_args()

R, T = a.max_num_seqs, a.max_batched
pref = f"res/{a.gpu}_{a.model}"
dex, _ = E.load_curve(f"{pref}_dec_exact_L{a.ctx}.json", "decode")
dpad, _ = E.load_curve(f"{pref}_dec_pad_L{a.ctx}.json", "decode")
pex, _ = E.load_curve(f"{pref}_pre_exact.json", "prefill")
ppad, _ = E.load_curve(f"{pref}_pre_pad.json", "prefill")
peag, _ = E.load_curve(f"{pref}_pre_eager.json", "prefill")
dmodel = E.family_model(dex, dpad, None, R, smooth=True)    # isotonic g: no noise-chasing
pmodel = E.family_model(pex, ppad, peag, T, smooth=True)

pd, pm, info = E.step_hist(a.profile, R, T)
prof = json.load(open(a.profile))
T_prof = max(prof["makespan"], 1e-6)
dcand = np.array(sorted(k for k in dex if k <= R))
pcand = np.array(sorted(k for k in pex if k <= T))
# decode ceiling: generous cover of the largest observed decode batch (the remaining
# batches fall back to token-keyed graphs in vLLM 0.34, never to a wrong result)
obs = int(np.nonzero(pd)[0].max()) if pd.sum() else 1
need = min(R, int(np.ceil(1.5 * obs)))
dceil = int(dcand[dcand >= need][0]) if (dcand >= need).any() else int(dcand[-1])
fd = E.family(pd, dmodel, cand=dcand)
fp = E.family(pm, pmodel, cand=pcand)

sets = {}
dd, dp_ = E.vllm034_default(R, T)
sets["default"] = (dd, dp_)
for K in (12, 24):
    (Sd, Sp), ks, _ = E.graphpick([fd, fp], K=K, ceilings=[dceil, None])
    sets[f"gp{K}"] = (Sd, Sp)
lam = [1000.0 * a.tau_d * T_prof / a.life, 1000.0 * a.tau_p * T_prof / a.life]
(Sd, Sp), ks, vals = E.graphpick([fd, fp], lams=lam, ceilings=[dceil, None])
sets["gp_priced"] = (Sd, Sp)
u = lambda k, mx: sorted({max(1, round(mx * (i + 1) / k)) for i in range(k)})
sets["uniform12"] = (u(6, dceil), u(6, 512))
p2 = lambda mx: sorted({2 ** i for i in range(20) if 2 ** i <= mx} | {mx})
sets["pow2"] = (p2(R), p2(512))
out = {}
for name, (Sd, Sp) in sets.items():
    pred = fd.cost(Sd) + fp.cost(Sp)
    out[name] = dict(dsizes=list(map(int, Sd)), psizes=list(map(int, Sp)), K=len(Sd) + len(Sp), pred_ms=pred)
ref = out["default"]["pred_ms"]
for v in out.values():
    v["pred_rel"] = v["pred_ms"] / ref - 1
out["_info"] = dict(info, decode_ceiling=dceil, max_obs_decode=obs, T_prof=T_prof, lam=lam,
                    eager_pred_ms=fd.cost([]) + fp.cost([]))
json.dump(out, open(a.out, "w"), indent=1)
for k, v in out.items():
    if not k.startswith("_"):
        print(f"{k:10s} K={v['K']:3d} pred={v['pred_rel']*100:+6.2f}%  D={v['dsizes'][:14]}  P={v['psizes'][:14]}")
print(out["_info"])
