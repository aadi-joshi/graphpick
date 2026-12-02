# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Figures of the 0.32 study; the 0.34 figures are made by plots34.py.
"""Paper figures (matplotlib, PDF). Palette: reference categorical order."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import evaluate as E
import cssel as C

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#c98500",
                                                           "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "pdf.fonttype": 42, "legend.frameon": False,
})
MODELS = [("q05", "Qwen2.5-0.5B"), ("q15", "Qwen2.5-1.5B"), ("q7", "Qwen2.5-7B"), ("olmoe", "OLMoE-1B-7B")]
GPUS = [("a10g", "NVIDIA A10G"), ("l4", "NVIDIA L4")]
COL = [BLUE, ORANGE, AQUA, VIOLET]
os.makedirs("fig", exist_ok=True)


def fig_curves():
    ms = [(m, mn) for m, mn in MODELS if all("c_dec" in E.load_curves(g, m) for g, _ in GPUS)]
    fig, axes = plt.subplots(len(ms), 2, figsize=(7.0, 1.75 * len(ms) + 0.4), squeeze=False)
    n = np.arange(1, E.NMAX + 1)
    for r, (m, mname) in enumerate(ms):
        for col, (g, gname) in enumerate(GPUS):
            ax = axes[r, col]
            cu = E.load_curves(g, m)
            ax.plot(n, cu["c_dec"][1:], color=BLUE, label="CUDA graph (FULL)")
            if "e_dec" in cu:
                ax.plot(n, cu["e_dec"][1:], color=ORANGE, lw=1.1, label="eager (no graph)")
            ax.set_xlim(0, 512)
            ax.set_ylim(0, None)
            ax.set_title(f"{mname} on {gname.split()[-1]}", loc="left")
            if r == len(ms) - 1:
                ax.set_xlabel("decode batch size $s$ (tokens per step)")
            if col == 0:
                ax.set_ylabel("ms / step")
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("fig/curves.pdf")


def fig_zoom(g="a10g", m="q05", K=8, prof=None):
    cu = E.load_curves(g, m)
    c = cu["c_dec"]
    chat = np.minimum.accumulate(c[::-1])[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    n = np.arange(1, 257)
    ax.plot(n, c[1:257], color=BLUE, label="measured graph latency $c(s)$")
    ax.plot(n, chat[1:257], color=INK2, lw=1.0, ls=(0, (1, 1.5)), label=r"suffix minimum $\hat c(s)$")
    d = C.vllm_default(512)
    # dominated: slower (by >2%) than some LARGER size in the same default list
    dom = [s for s in d if s <= 256 and any(c[s] > 1.02 * c[t] for t in d if t > s)]
    ok = [s for s in d if s <= 256 and s not in dom]
    ax.scatter(ok, c[ok], s=14, color=ORANGE, zorder=3, label="vLLM default size")
    ax.scatter(dom, c[dom], s=22, facecolors="white", edgecolors=RED, linewidths=1.2, zorder=4,
               label=f"default size dominated by a larger one ({len(dom)})")
    ax.set_xlabel("captured size $s$ (tokens)")
    ax.set_ylabel("GPU forward time (ms)")
    ax.set_xlim(0, 256)
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(f"fig/zoom_{g}_{m}.pdf")
    return dom


def fig_pareto(path="res/pareto.json", pick=None, fname="fig/pareto.pdf"):
    d = json.load(open(path))["frontiers"]
    if pick:
        d = [r for r in d if (r["gpu"], r["model"], r["trace"]) in pick]
    n = len(d)
    cols = min(3, n)
    rows_ = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_, cols, figsize=(7.0, 2.25 * rows_), squeeze=False)
    gname = dict(GPUS); mname = dict(MODELS)
    tname = {"azure_conv": "Azure-conv", "azure_code": "Azure-code", "burstgpt": "BurstGPT"}
    for ax, r in zip(axes.flat, d):
        K = np.array(r["K"])
        best = np.min(np.array([v for v in r["base"].values()]), axis=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.plot(K, np.array(r["base"]["default-thinned"]) * 100, color=YELLOW, label="thinned default")
        ax.plot(K, best * 100, color=AQUA, label="best heuristic*")
        ax.plot(K, np.array(r["greedy"]) * 100, color=ORANGE, label="greedy")
        ax.plot(K, np.array(r["dp"]) * 100, color=BLUE, lw=2.0, label="OptiCap (DP)")
        ax.scatter([51], [0], color=INK, s=18, zorder=5)
        ax.annotate("vLLM default", (51, 0), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=7, color=INK2)
        ax.scatter([10], [r["pow2"] * 100], marker="s", color=INK2, s=14, zorder=5)
        ax.annotate("pow2", (10, r["pow2"] * 100), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_ylim(-max(4, -min(r["dp"]) * 100 + 1.5), 10)
        ax.set_title(f"{gname[r['gpu']].split()[-1]} · {mname[r['model']]} · {tname.get(r['trace'], r['trace'])}")
        ax.set_xlim(0, 52)
    for ax in axes[-1]:
        ax.set_xlabel("number of captured graphs $K$")
    for ax in axes[:, 0]:
        ax.set_ylabel("GPU time vs default (%)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(fname)


def fig_padded(g="a10g"):
    E.MOE_MODELS.add("q05")      # load the padded sweep for the dense model too (display only)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    n = np.arange(1, E.NMAX + 1)
    for ax, (m, mname) in zip(axes, [("q05", "Qwen2.5-0.5B (dense)"), ("olmoe", "OLMoE-1B-7B (MoE)")]):
        cu = E.load_curves(g, m)
        ax.plot(n, cu["c_dec"][1:], color=BLUE, label="$c(b)$: $b$ real tokens, graph $b$")
        ax.plot(n, cu["h_pad512"][1:], color=ORANGE, label="$h(b,512)$: $b$ real tokens padded to 512")
        ax.axhline(cu["c_dec"][512], color=INK2, lw=0.9, ls=(0, (3, 2)))
        ax.annotate("$c(512)$", (8, cu["c_dec"][512]), xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_title(f"{mname} on {dict(GPUS)[g].split()[-1]}", loc="left")
        ax.set_xlabel("real batch size $b$")
        ax.set_xlim(0, 512); ax.set_ylim(0, None)
    axes[0].set_ylabel("ms / step")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig("fig/padded.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["curves", "zoom"]
    if "padded" in which:
        fig_padded()
    if "pareto" in which:
        fig_pareto()
    if "curves" in which:
        fig_curves()
    if "zoom" in which:
        for g, _ in GPUS:
            print(g, "dominated default sizes:", fig_zoom(g, "q05"))
