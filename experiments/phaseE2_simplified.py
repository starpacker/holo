"""Option E: simplified pipelines (surrogate side only), declared before any FDTD result exists for them.

  B4  ensemble forward net + SHA, no VWCC (train(use_ens=True, vwcc=False, sha=True)), binarised at 0.5, no search.
  B5  B4 design + steepest-descent search with an RMSE-only objective (no uncertainty term), 5 rounds x 36 flips = 180 evaluations
      (same budget as B1 and B3).

Comparison logic (fixed a priori): B4 against B2 isolates VWCC; B5 against B4 isolates discrete search; B5 against B1 asks whether the
simplified method beats an equal-budget random-flip search started from the conventional network; B5 against B0 is the headline.
Same 24 frozen targets, same training seed as B0 to B3. Output: results/inverse/designs_E.json, experiments/design_patterns_E.json
(first 6 feasible + 6 design targets first, same ordering rule as make_design_patterns.py).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\holo\experiments")
import phaseB_inverse_methods as P  # noqa: E402

ROOT = r"C:\holo"


@torch.no_grad()
def J_rmse(b, y):
    m, _ = P.ens(b)
    return ((m - y) ** 2).mean(1).sqrt()


y = torch.from_numpy(P.T).to(P.dev)
net4 = P.train(True, False, True)
B = {"B4": P.design(net4, y)}
B["B5"] = P.ugr_search(B["B4"], y, objective=J_rmse)
res = {"kind": P.kind, "designs": {}, "surrogate": {}}
for k, b in B.items():
    res["designs"][k] = ["".join(str(int(v)) for v in row) for row in b.cpu().numpy()]
    res["surrogate"][k] = P.surrogate_metrics(b, y)
json.dump(res, open(os.path.join(ROOT, "results", "inverse", "designs_E.json"), "w"), indent=1)
old = json.load(open(os.path.join(ROOT, "results", "inverse", "designs.json")))
f = np.array([k == "feasible" for k in P.kind])
for k in ("B0", "B1", "B2", "B3"):
    a = np.array(old["surrogate"][k]["cycle_rmse_ens"])
    print(k, "ens-cycle RMSE feasible %.4f design %.4f" % (a[f].mean(), a[~f].mean()))
for k in B:
    a = np.array(res["surrogate"][k]["cycle_rmse_ens"])
    print(k, "ens-cycle RMSE feasible %.4f design %.4f" % (a[f].mean(), a[~f].mean()))
feas = [i for i, k in enumerate(P.kind) if k == "feasible"]
des = [i for i, k in enumerate(P.kind) if k == "design"]
order = feas[:6] + des[:6] + feas[6:] + des[6:]
pats = [{"id": "%s_t%02d" % (m, i), "bits": res["designs"][m][i]} for i in order for m in ("B4", "B5")]
json.dump(pats, open(os.path.join(ROOT, "experiments", "design_patterns_E.json"), "w"), indent=0)
allbits = set(p["bits"] for p in pats)
known = set(s for m in ("B0", "B1", "B2", "B3") for s in old["designs"][m])
print(len(pats), "patterns,", len(allbits), "unique,", len(allbits - known), "not already simulated")
