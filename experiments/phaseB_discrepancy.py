"""Surrogate-vs-FDTD discrepancy on pilot rows with the single frozen post-processing rule.
Usage: python phaseB_discrepancy.py CFG1,CFG2 OUTNAME
Reports RMSE of (FDTD encoding vs stored label), (surrogate f0 / ensemble vs FDTD encoding), (surrogate vs stored label),
and a mismatched-pair null (FDTD encoding of row i vs stored label of other pilot rows)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\holo")
sys.path.insert(0, r"C:\holo\experiments")
import fdtd_encode as fe  # noqa: E402
from train_back import StO  # noqa: E402

ROOT = r"C:\holo"
cfgs = sys.argv[1].split(",")
outname = sys.argv[2]
rule = fe.load_rule()
st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
X = np.array([[float(c) for c in s] for s in st], dtype=np.float32)
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])


def load(p):
    n = StO()
    n.load_state_dict(torch.load(p, map_location="cpu"))
    return n.eval()


f0 = load(os.path.join(ROOT, "results", "forward_v0_seed20261202", "best_state.pt"))
ens = [load(os.path.join(ROOT, "results", "forward_ens", "member%d.pt" % k)) for k in range(5)]
rows = {}
for c in cfgs:
    for i, k in fe.ledger(c).items():
        if i.startswith("row"):
            rows[int(i[3:])] = k
r = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
out = ["rule: %s" % rule, "rows: %s" % sorted(rows)]
E, S0, SE = {}, {}, {}
with torch.no_grad():
    for i, k in rows.items():
        E[i] = fe.encode(fe.load_key(k), rule)[0]
        x = torch.from_numpy(X[i:i + 1])
        S0[i] = f0(x)[0].numpy()
        SE[i] = torch.stack([m(x)[0] for m in ens]).mean(0).numpy()
ks = sorted(rows)
for i in ks:
    out.append("row%d  fdtd-vs-label %.4f | f0-vs-fdtd %.4f | ens-vs-fdtd %.4f | f0-vs-label %.4f" %
               (i, r(E[i], Y[i]), r(S0[i], E[i]), r(SE[i], E[i]), r(S0[i], Y[i])))
mean = lambda f: np.mean([f(i) for i in ks])
out.append("MEAN fdtd-vs-label %.4f | f0-vs-fdtd %.4f | ens-vs-fdtd %.4f | f0-vs-label %.4f" %
           (mean(lambda i: r(E[i], Y[i])), mean(lambda i: r(S0[i], E[i])), mean(lambda i: r(SE[i], E[i])), mean(lambda i: r(S0[i], Y[i]))))
null_fl = np.mean([r(E[i], Y[j]) for i in ks for j in ks if i != j])
null_sf = np.mean([r(S0[i], E[j]) for i in ks for j in ks if i != j])
out.append("NULL mismatched pairs: fdtd(i)-vs-label(j) %.4f | f0(i)-vs-fdtd(j) %.4f" % (null_fl, null_sf))
rng = np.random.default_rng(20261231)
nl = np.mean([r(E[i], Y[rng.integers(len(Y))]) for i in ks for _ in range(200)])
out.append("NULL random dataset labels vs fdtd: %.4f" % nl)
print("\n".join(out))
open(os.path.join(ROOT, "results", outname), "w").write("\n".join(out) + "\n")
