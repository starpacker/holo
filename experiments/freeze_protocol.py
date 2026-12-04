"""Freeze B2 unit-test targets (before any comparative result exists) and write targets_frozen.npz.

Feasible targets: 12 rows drawn with a fixed seed from the rotation-grouped TEST split of
results/forward_v0_seed20261202/split.npz, excluding pilot rows and excluding every row whose
180-degree rotation class contains a train/val row (so the hidden geometry has no near-copy in the
design library).
Design targets: 12 random phase fields (30 phases = 3 wavelengths x 10 angles), seed fixed, encoded as
the dataset's sin/cos pair, (sin(phi)/2+0.5, cos(phi)/2+0.5). These may be infeasible by construction.
Usage: python freeze_protocol.py
"""
import json
import os

import numpy as np

ROOT = r"C:\holo"
SEED_FEAS = 20261203
SEED_DES = 20261204
N_FEAS = 12
N_DES = 12

st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
sp = np.load(os.path.join(ROOT, "results", "forward_v0_seed20261202", "split.npz"))
pilot = {0, 8632, 16536, 18999, 23589, 24211, 33832, 35660}
cls = [min(s, s[::-1]) for s in st]
trainval_cls = {cls[i] for i in np.concatenate([sp["train"], sp["val"]])}
cand = [int(i) for i in sp["test"] if int(i) not in pilot and cls[int(i)] not in trainval_cls]
rng = np.random.RandomState(SEED_FEAS)
feas = sorted(rng.choice(cand, N_FEAS, replace=False).tolist())

rng2 = np.random.RandomState(SEED_DES)
phi = rng2.uniform(-np.pi, np.pi, size=(N_DES, 30))
des = np.zeros((N_DES, 60))
des[:, 0::2] = np.sin(phi) / 2 + 0.5
des[:, 1::2] = np.cos(phi) / 2 + 0.5

np.savez(os.path.join(ROOT, "experiments", "targets_frozen.npz"),
         feasible_rows=np.array(feas), design_phase=phi, design_target=des)
json.dump({"feasible_rows": feas, "n_candidates": len(cand),
           "feasible_bits": {str(i): st[i] for i in feas}},
          open(os.path.join(ROOT, "experiments", "targets_frozen.json"), "w"), indent=1)
print("candidates", len(cand), "feasible rows", feas)
