"""Evaluation for the 96-run stage 1+2 comparison (B0-B3, config b2_designs, 12 feasible + 12 design targets) and for option E
(B4, B5, config b2_designs_E). Same metric and rule as phaseB_evaluate.py: unweighted RMSE between the FDTD-derived 60-element
encoding and the target encoding, paired bootstrap (95% CI, 10,000 resamples, seed 20261220), feasible and design reported separately.
Cache keys are recomputed from the pattern bits exactly as fdtd_batch.py does, so duplicate geometries that were cache hits still resolve.
Output: results/phaseE2_eval.txt and .json. No decision is made here.
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\holo\experiments")
import fdtd_encode as fe  # noqa: E402

ROOT = r"C:\holo"
rule = fe.load_rule()
tg = np.load(os.path.join(ROOT, "experiments", "targets_frozen.npz"))
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])
T = np.concatenate([Y[tg["feasible_rows"]], tg["design_target"].astype(np.float32)])
kind = ["feasible"] * len(tg["feasible_rows"]) + ["design"] * len(tg["design_target"])
tpl = open(os.path.join(ROOT, "fdtd", "Double-sided_template.lsf"), encoding="utf-8").read().splitlines()
cfg = {"mesh": None, "reduced": True, "template": hashlib.sha1("\n".join(tpl).encode()).hexdigest()[:10], "grid": "8x8_offset11"}


def key_of(bits):
    return hashlib.sha1((bits + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:16]


designs = {}
for f in ("designs.json", "designs_E.json"):
    designs.update(json.load(open(os.path.join(ROOT, "results", "inverse", f)))["designs"])
rm = {}
missing = []
for m, bl in designs.items():
    for t, bits in enumerate(bl):
        k = key_of(bits)
        try:
            arr = fe.load_key(k)
        except Exception:
            missing.append("%s_t%02d" % (m, t))
            continue
        e = fe.encode(arr, rule)[0]
        rm[(m, t)] = float(np.sqrt(np.mean((e - T[t]) ** 2)))
lines = []


def log(s):
    print(s)
    lines.append(s)


log("missing results: %d %s" % (len(missing), missing[:10]))
rng = np.random.default_rng(20261220)
out = {"means": {}, "paired": {}}
idx = {"feasible": [i for i, k in enumerate(kind) if k == "feasible"], "design": [i for i, k in enumerate(kind) if k == "design"]}
methods = [m for m in ("B0", "B1", "B2", "B3", "B4", "B5") if any((m, t) in rm for t in range(24))]
for kd, ids in idx.items():
    for m in methods:
        v = [rm[(m, t)] for t in ids if (m, t) in rm]
        out["means"]["%s_%s" % (kd, m)] = [float(np.mean(v)), len(v)]
        log("%s %s mean FDTD RMSE %.4f (n=%d)" % (kd, m, np.mean(v), len(v)))
pairs = [("B3", "B0"), ("B3", "B1"), ("B3", "B2"), ("B2", "B0"), ("B1", "B0"),
         ("B4", "B0"), ("B4", "B1"), ("B4", "B2"), ("B5", "B0"), ("B5", "B1"), ("B5", "B3"), ("B5", "B4")]
for kd, ids in idx.items():
    for a, b in pairs:
        ts = [t for t in ids if (a, t) in rm and (b, t) in rm]
        if len(ts) < 3:
            continue
        d = np.array([rm[(a, t)] - rm[(b, t)] for t in ts])
        bs = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(10000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w, l = int((d < 0).sum()), int((d > 0).sum())
        log("%s %s-%s: %.4f CI[%.4f,%.4f] wins %d losses %d (n=%d)" % (kd, a, b, d.mean(), lo, hi, w, l, len(d)))
        out["paired"]["%s_%s-%s" % (kd, a, b)] = {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "wins": w, "losses": l, "n": len(d)}
json.dump(out, open(os.path.join(ROOT, "results", "phaseE2_eval.json"), "w"), indent=1)
open(os.path.join(ROOT, "results", "phaseE2_eval.txt"), "w").write("\n".join(lines) + "\n")
