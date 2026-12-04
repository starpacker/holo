"""Phase B2 evaluation: independent FDTD metric for methods B0-B3 on the frozen targets.
Usage: python phaseB_evaluate.py CONFIG_NAME [N_PER_KIND]   (N_PER_KIND = 6 or 12; first N of each list, frozen order)
Rule: experiments/postproc_rule.json (chosen once from the pilot). Writes results/phaseB_eval_<CONFIG>.json and .txt
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\holo\experiments")
import fdtd_encode as fe  # noqa: E402

ROOT = r"C:\holo"
CFG = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
rule = fe.load_rule()
tg = np.load(os.path.join(ROOT, "experiments", "targets_frozen.npz"))
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])
T = np.concatenate([Y[tg["feasible_rows"]], tg["design_target"].astype(np.float32)])
idx = {"feasible": list(range(N)), "design": list(range(12, 12 + N))}
led = fe.ledger(CFG)
M = ["B0", "B1", "B2", "B3"]
rm, wl_rm, amp = {}, {}, {}
for m in M:
    for t in range(24):
        key = led.get("%s_t%02d" % (m, t))
        if key is None:
            continue
        e, ph, a = fe.encode(fe.load_key(key), rule)
        d = e - T[t]
        rm[(m, t)] = float(np.sqrt(np.mean(d ** 2)))
        wl_rm[(m, t)] = [float(np.sqrt(np.mean(d[k * 20:(k + 1) * 20] ** 2))) for k in range(3)]
        amp[(m, t)] = float(np.mean(a))
rng = np.random.default_rng(20261220)
out, lines = {}, []


def log(s):
    print(s)
    lines.append(s)


def boot(diff):
    diff = np.asarray(diff)
    bs = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(10000)]
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


for kind, ts in idx.items():
    for m in M:
        v = [rm[(m, t)] for t in ts if (m, t) in rm]
        log("%s %s n=%d mean FDTD RMSE %.4f  per-wl %s" % (kind, m, len(v), np.mean(v) if v else float("nan"),
            np.round(np.mean([wl_rm[(m, t)] for t in ts if (m, t) in rm], 0), 4).tolist() if v else ""))
        out["%s_%s" % (kind, m)] = v
    for a, b in (("B3", "B0"), ("B2", "B0"), ("B3", "B1"), ("B1", "B0"), ("B3", "B2")):
        ts2 = [t for t in ts if (a, t) in rm and (b, t) in rm]
        if not ts2:
            continue
        d = [rm[(a, t)] - rm[(b, t)] for t in ts2]
        mean, lo, hi = boot(d)
        w = sum(x < 0 for x in d)
        log("%s %s-%s: mean diff %.4f CI [%.4f, %.4f] wins %d losses %d n=%d" % (kind, a, b, mean, lo, hi, w, len(d) - w, len(d)))
log("mean transmitted amplitude per method: %s" % {m: round(float(np.mean([amp[(m, t)] for t in range(24) if (m, t) in amp])), 4) for m in M})
json.dump({"rule": rule, "rmse": {"%s_t%02d" % k: v for k, v in rm.items()}}, open(os.path.join(ROOT, "results", "phaseB_eval_%s.json" % CFG), "w"), indent=1)
open(os.path.join(ROOT, "results", "phaseB_eval_%s.txt" % CFG), "w").write("\n".join(lines) + "\n")
