"""Turn results/inverse/designs.json into a pattern list for fdtd_batch.py.
Order: the minimum set first (first 6 feasible + first 6 design targets, all four methods), then the rest,
so a pre-declared budget cut (protocol.yaml budget_cut_rule) never depends on any result.
Duplicate geometries are kept as separate ids but share one cache key (no repeat solve)."""
import json
import os

ROOT = r"C:\holo"
d = json.load(open(os.path.join(ROOT, "results", "inverse", "designs.json")))
kind = d["kind"]
feas = [i for i, k in enumerate(kind) if k == "feasible"]
des = [i for i, k in enumerate(kind) if k == "design"]
first = feas[:6] + des[:6]
rest = feas[6:] + des[6:]
pats = []
for i in first + rest:
    for m in ("B0", "B1", "B2", "B3"):
        pats.append({"id": "%s_t%02d" % (m, i), "bits": d["designs"][m][i]})
json.dump(pats, open(os.path.join(ROOT, "experiments", "design_patterns.json"), "w"), indent=0)
print(len(pats), "patterns,", len(set(p["bits"] for p in pats)), "unique")
