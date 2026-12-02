"""Paper figures for the vLLM 0.34 study (matplotlib, PDF).
Palette: reference categorical order (blue, orange, aqua, yellow, magenta, green, violet, red),
assigned in fixed order; markers/linestyles added for print."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Draws the paper's figures (saved as PDF + PNG in fig34/). One function per figure:
#   fig_curves34  -> Fig. "measured family costs": step time vs batch size with its own
#                    graph, padded to the largest graph, and with no graph
#   fig_padmodel  -> Fig. "a padded step is not a full step" (old model vs measured)
#   fig_padcost   -> padded-cost diagnostic panels
#   fig_validate  -> predicted vs measured change (separable vs full-graph model)
#   fig_e2e       -> change in GPU time / throughput vs vLLM default, with 95% CIs
# Usage: python plots34.py curves34 padmodel e2e validate
# =============================================================================
import json, os, sys
import numpy as np
import matplotlib
# "Agg" = draw to files only (no window), so it works on a server without a screen
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import evaluate2 as E

# colour palette, always used in this order (same series = same colour in every figure)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRID, TXT, TXT2 = "#e6e6e6", "#191919", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#bbbbbb",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
OUT = "fig34"
os.makedirs(OUT, exist_ok=True)


# common look for every panel: light grid, no top/right border
def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def logticks(ax):
    """Readable log-scale y ticks: 1-2-5 per decade, denser when the panel spans less than a decade."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = ax.get_ylim()
    for mant in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)):
        t = [m * 10.0 ** e for e in range(-1, 5) for m in mant if lo <= m * 10.0 ** e <= hi]
        if len(t) >= 3:
            break
    ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))


# {size: time} dictionary -> sorted x and y arrays for plotting
def series(curve):
    k = sorted(curve)
    return np.array(k), np.array([curve[x] for x in k])


def fig_padcost(gpus=("l4", "t4"), model="q06", L=1024):
    rows = [g for g in gpus if os.path.exists(f"{g}/res/{g}_{model}_dec_exact_L{L}.json")]
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.0, 2.1 * len(rows)), squeeze=False)
    for i, g in enumerate(rows):
        p = f"{g}/res/{g}_{model}"
        ax = axes[i][0]
        ex, _ = E.load_curve(f"{p}_dec_exact_L{L}.json", "decode")
        x, y = series(ex); ax.plot(x, y, color=C[0], label="exact size $c(n)$")
        if os.path.exists(f"{p}_dec_pad_L{L}.json"):
            pd, _ = E.load_curve(f"{p}_dec_pad_L{L}.json", "decode")
            x, y = series(pd); ax.plot(x, y, color=C[1], ls="--", label="padded to 256 $h_n(256)$")
        fc = f"{g}/res/{g}_{model}_dec_eager_L{L}.json"
        if os.path.exists(fc):
            ee, _ = E.load_curve(fc, "decode")
            x, y = series(ee); ax.plot(x, y, color=C[2], ls=":", label="no graph $e(n)$")
        ax.set_xlabel("decode batch $n$ (requests)"); ax.set_ylabel("GPU ms / step")
        ax.set_title(f"{g.upper()}: decode, context {L}", loc="left")
        ax.legend(frameon=False, loc="upper left"); style(ax)
        ax = axes[i][1]
        if os.path.exists(f"{p}_pre_exact.json"):
            pe, _ = E.load_curve(f"{p}_pre_exact.json", "prefill")
            x, y = series(pe); ax.plot(x, y, color=C[0], label="exact size $c(t)$")
            if os.path.exists(f"{p}_pre_pad.json"):
                pp, _ = E.load_curve(f"{p}_pre_pad.json", "prefill")
                x, y = series(pp); ax.plot(x, y, color=C[1], ls="--", label="padded to 2048")
            if os.path.exists(f"{p}_pre_eager.json"):
                pg, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
                x, y = series(pg); ax.plot(x, y, color=C[2], ls=":", label="no graph $e(t)$")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("prefill tokens $t$"); ax.set_ylabel("GPU ms / step")
            ax.set_title(f"{g.upper()}: token-keyed (PIECEWISE)", loc="left")
            ax.legend(frameon=False, loc="upper left")
        style(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/padcost.pdf"); fig.savefig(f"{OUT}/padcost.png", dpi=200)
    print("wrote padcost")


def fig_padmodel(g="l4", model="q06"):
    """measured cost of padding vs the full-graph model's prediction h_n(s) = c(s)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))
    for ax, L in zip(axes[:2], (16, 1024)):
        ex, _ = E.load_curve(f"{g}/res/diag_exact{L}.json", "decode")
        pd, _ = E.load_curve(f"{g}/res/diag_pad{L}.json", "decode")
        n = np.array(sorted(k for k in ex if k in pd and k < 64))
        meas = np.array([pd[k] - ex[k] for k in n]); full = np.array([ex[64] - ex[k] for k in n])
        ax.plot(n, full, color=C[1], ls="--", marker="^", ms=2.5, label="full-graph model $c(64)-c(n)$")
        ax.plot(n, meas, color=C[0], marker="o", ms=2.5, label="measured $h_n(64)-c(n)$")
        ax.set_title(f"decode, context {L}: pad $n\\to64$", loc="left")
        ax.set_xlabel("real batch $n$ (requests)"); style(ax)
    axes[0].set_ylabel("added GPU ms per step")
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right")
    ax = axes[2]
    pe, _ = E.load_curve(f"{g}/res/{g}_{model}_pre_exact.json", "prefill")
    pp, _ = E.load_curve(f"{g}/res/{g}_{model}_pre_pad.json", "prefill")
    t = np.array(sorted(k for k in pe if k in pp and k < 2048))
    ax.plot(t, [pe[2048] - pe[k] for k in t], color=C[1], ls="--", label="full-graph model")
    ax.plot(t, [pp[k] - pe[k] for k in t], color=C[0], label="measured")
    ax.set_xscale("log", base=2)
    ax.set_title("token-keyed: pad $t\\to2048$", loc="left")
    ax.set_xlabel("real tokens $t$"); style(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/padmodel.pdf"); fig.savefig(f"{OUT}/padmodel.png", dpi=200)
    print("wrote padmodel")


def fig_curves34(cols=(("l4", "q06", "L4, 0.6B"), ("l4", "q8", "L4, 8B"), ("t4", "q06", "T4, 0.6B")), L=1024):
    cols = [c for c in cols if os.path.exists(f"{c[0]}/res/{c[0]}_{c[1]}_dec_exact_L{L}.json")]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.0, 3.5), squeeze=False)
    for j, (g, m, title) in enumerate(cols):
        p = f"{g}/res/{g}_{m}"
        ax = axes[0][j]
        for k, (suf, lab, ls) in enumerate((("dec_exact", "exact size", "-"), ("dec_pad", "padded to largest graph", "--"),
                                             ("dec_eager", "no graph", ":"))):
            f = f"{p}_{suf}_L{L}.json"
            if not os.path.exists(f) and suf == "dec_eager" and g == "l4" and m == "q06":
                f = "l4/res/diag_eager1024.json"
            if os.path.exists(f):
                x, y = series(E.load_curve(f, "decode")[0]); ax.plot(x, y, color=C[k], ls=ls, label=lab)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); logticks(ax)
        ax.set_title(f"{title}: decode (1K context)", loc="left", fontsize=7)
        ax.set_xlabel("decode batch (requests)"); style(ax)
        ax = axes[1][j]
        for k, (suf, lab, ls) in enumerate((("pre_exact", "exact size", "-"), ("pre_pad", "padded to 2048", "--"),
                                             ("pre_eager", "no graph", ":"))):
            f = f"{p}_{suf}.json"
            if os.path.exists(f):
                x, y = series(E.load_curve(f, "prefill")[0]); ax.plot(x, y, color=C[k], ls=ls, label=lab)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); logticks(ax)
        ax.set_title(f"{title}: token-keyed steps", loc="left", fontsize=7)
        ax.set_xlabel("tokens per step"); style(ax)
    axes[0][0].set_ylabel("GPU ms / step"); axes[1][0].set_ylabel("GPU ms / step")
    h, l = axes[0][0].get_legend_handles_labels()
    l = [x.replace("padded to largest graph", "padded to the largest graph (256 requests / 2048 tokens)") for x in l]
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{OUT}/curves34.pdf"); fig.savefig(f"{OUT}/curves34.png", dpi=200)
    print("wrote curves34")


def fig_validate(pattern="res34/validate34_*.json"):
    import glob
    rows = [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f))]
    if not rows:
        return
    me = np.array([100 * r["meas"] for r in rows]); sd = np.array([100 * r["meas_sd"] for r in rows])
    ps = np.array([100 * r["pred_sep"] for r in rows]); pf = np.array([100 * r["pred_full"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9))
    for ax, pred, col, mk, title in ((axes[0], ps, C[0], "o", "separable model"),
                                     (axes[1], pf, C[1], "^", "full-graph model")):
        lo, hi = min(me.min(), pred.min()) - 0.5, max(me.max(), pred.max()) + 0.5
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8)
        ax.errorbar(pred, me, yerr=sd, fmt=mk, color=col, ms=3, lw=0.7, capsize=1)
        ax.set_title(title, loc="left", fontsize=7); ax.set_xlabel("predicted $\\Delta$ (%)")
        ax.set_xlim(lo, hi); ax.set_ylim(me.min() - 1, me.max() + 1); style(ax)
    axes[0].set_ylabel("measured $\\Delta$ (%)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/validate.pdf"); fig.savefig(f"{OUT}/validate.png", dpi=200)
    print("wrote validate", len(rows))


def fig_e2e(path="res34/e2e34.json", metric="gpu_s"):
    rows = json.load(open(path))
    cfgs = sorted({(r["gpu"], r["cfg"]) for r in rows if r["cfg"] != "D"})
    order = ["gp12", "gp24", "gp_priced", "uniform12", "pow2", "eager"]
    label = {"gp12": "GraphPick-12", "gp24": "GraphPick-24", "gp_priced": "GraphPick (priced)",
             "uniform12": "uniform-12", "pow2": "powers of two", "eager": "no graphs"}
    col = {"gp12": C[0], "gp24": C[0], "gp_priced": C[0], "uniform12": C[1], "pow2": C[2], "eager": C[3]}
    mk = {"gp12": "o", "gp24": "s", "gp_priced": "D", "uniform12": "^", "pow2": "v", "eager": "x"}
    fig, axes = plt.subplots(1, len(cfgs), figsize=(7.0, 1.9), sharey=True, squeeze=False)
    for ax, (g, c) in zip(axes[0], cfgs):
        for i, s in enumerate(order):
            r = next((r for r in rows if r["gpu"] == g and r["cfg"] == c and r["set"] == s), None)
            if not r or r.get("rel_" + metric) is None:
                continue
            v, e = 100 * r["rel_" + metric], 100 * (r.get("ci_" + metric) or 0)
            ax.errorbar([v], [i], xerr=[[e], [e]], fmt=mk[s], color=col[s], ms=4, capsize=1.5, lw=1)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(f"{g.upper()}-{c}", loc="left"); style(ax)
        ax.tick_params(axis="x", labelsize=6)
    axes[0][0].set_yticks(range(len(order))); axes[0][0].set_yticklabels([label[s] for s in order])
    axes[0][0].invert_yaxis()
    fig.supxlabel("change in total GPU time vs. vLLM default (%)", fontsize=7, y=0.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e2e_{metric}.pdf"); fig.savefig(f"{OUT}/e2e_{metric}.png", dpi=200)
    print("wrote e2e", metric)


if __name__ == "__main__":
    what = sys.argv[1:] or ["padcost"]
    if "curves34" in what:
        fig_curves34()
    if "validate" in what:
        fig_validate()
    if "padmodel" in what:
        fig_padmodel()
    if "padcost" in what:
        fig_padcost()
    if "e2e" in what:
        fig_e2e(); fig_e2e(metric="thr")
