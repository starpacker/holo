"""Regenerate every figure from saved artifacts. Never invents numbers: each panel is read from results/.
Run: python figures\\make_figures.py
Panels that depend on artifacts that do not exist yet are skipped with a message.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"C:\holo"
OUT_SUP = os.path.join(ROOT, "figures", "supporting")
OUT_MAIN = os.path.join(ROOT, "figures", "main")
os.makedirs(OUT_SUP, exist_ok=True)
os.makedirs(OUT_MAIN, exist_ok=True)


def fig_ablation():
    p = os.path.join(ROOT, "results", "phaseC_ablation.json")
    if not os.path.exists(p):
        print("skip ablation: no", p)
        return
    d = json.load(open(p))
    names = {"A": "A: plain\nsingle net", "E": "E: ensemble", "V": "V: +VWCC", "S": "S: +SHA", "VS": "VS: VWCC+SHA"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for a, split in zip(ax, ("feasible", "design")):
        xs = np.arange(len(names))
        m = [np.mean([r["rmse_indep"] for r in d["%s_%s" % (k, split)]]) for k in names]
        s = [np.std([r["rmse_indep"] for r in d["%s_%s" % (k, split)]]) for k in names]
        a.bar(xs, m, yerr=s, color="#4c78a8", capsize=3)
        for x, k in zip(xs, names):
            v = [r["rmse_indep"] for r in d["%s_%s" % (k, split)]]
            a.plot([x] * len(v), v, "k.", ms=4)
        a.set_xticks(xs)
        a.set_xticklabels(list(names.values()), fontsize=6)
        a.set_title("%s targets" % split, fontsize=8)
        a.set_ylabel("RMSE vs independent forward net", fontsize=7)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_SUP, "S_ablation_components.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for a, split in zip(ax, ("feasible", "design")):
        s = d["search_" + split]
        ks = list(s)
        a.bar(range(len(ks)), [s[k]["rmse_indep"] for k in ks], color="#f58518")
        a.set_xticks(range(len(ks)))
        a.set_xticklabels([k.replace("_", "\n") for k in ks], fontsize=6)
        a.set_title("%s targets, discrete search" % split, fontsize=8)
        a.set_ylabel("RMSE vs independent forward net", fontsize=7)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_SUP, "S_ablation_search.png"), dpi=200)
    plt.close(fig)
    print("ablation figures written")


def fig_phaseB():
    """Main figure: independent FDTD RMSE per method (B0-B3) on frozen feasible and design targets."""
    p = os.path.join(ROOT, "results", "phaseB_eval_b2_designs.json")
    if not os.path.exists(p):
        print("phaseB figure skipped: artifact missing")
        return
    r = json.load(open(p))["rmse"]
    os.makedirs(os.path.join(ROOT, "figures", "main"), exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, (kind, ts) in zip(axs, (("Feasible targets", range(0, 6)), ("Design targets", range(12, 18)))):
        for i, m in enumerate(["B0", "B1", "B2", "B3"]):
            v = [r["%s_t%02d" % (m, t)] for t in ts if "%s_t%02d" % (m, t) in r]
            ax.scatter([i] * len(v), v, s=14, alpha=0.6, color="0.4")
            if v:
                ax.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, color="C3", lw=2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["B0", "B1", "B2", "B3"])
        ax.set_title(kind, fontsize=9)
    axs[0].set_ylabel("FDTD-derived RMSE vs target")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "main", "Fig_phaseB_fdtd_rmse.png"), dpi=300)
    plt.close(fig)
    print("phaseB figure written")


def fig_phaseE():
    """Main figure: desired-order efficiency per channel for supercells B0-B3 (from results/phaseE/<name>/efficiency.json)."""
    data = {}
    for m in ("B0", "B1", "B2", "B3"):
        p = os.path.join(ROOT, "results", "phaseE", m, "efficiency.json")
        if os.path.exists(p):
            data[m] = json.load(open(p))
    if not data:
        print("phaseE figure skipped: no efficiency.json")
        return
    chans = list(next(iter(data.values())))
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    w = 0.8 / len(data)
    for i, (m, d) in enumerate(data.items()):
        ax.bar(np.arange(len(chans)) + i * w, [d[c]["desired_order_eff"] for c in chans], w, label=m)
    ax.axhline(0.01, color="k", ls="--", lw=0.8)
    ax.set_xticks(np.arange(len(chans)) + 0.4 - w / 2)
    ax.set_xticklabels([c.replace("_", "\n") for c in chans], fontsize=7)
    ax.set_ylabel("Efficiency into desired order")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_MAIN, "Fig_phaseE_device.png"), dpi=300)
    plt.close(fig)
    print("phaseE figure written")


if __name__ == "__main__":
    fig_ablation()
    fig_phaseB()
    fig_phaseE()
