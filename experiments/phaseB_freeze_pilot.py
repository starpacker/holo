"""Phase B1: freeze the pilot pattern list (seeded, chosen before any result is seen).

Row 0 plus 7 dataset rows drawn with seed 20261202 from rows whose 180-degree
rotation class is unique in the dataset (so the pilot rows are not ambiguous).
Writes experiments/pilot_patterns.json and results/phaseB_pilot_rows.txt.
"""
import json
import os
import numpy as np

ROOT = r"C:\holo"
st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
SEED = 20261202


def rot180(s):
    return s[::-1]


cls = {}
for i, s in enumerate(st):
    cls.setdefault(min(s, rot180(s)), []).append(i)

unique_rows = [v[0] for v in cls.values() if len(v) == 1 and v[0] != 0]
rng = np.random.RandomState(SEED)
picked = sorted(rng.choice(unique_rows, size=7, replace=False).tolist())
rows = [0] + picked

pats = [{"id": f"row{r}", "bits": st[r]} for r in rows]
with open(os.path.join(ROOT, "experiments", "pilot_patterns.json"), "w") as f:
    json.dump(pats, f)

lines = [f"seed={SEED}", f"n_rows={len(st)}", f"n_unique_rot_classes_single={len(unique_rows)}"]
for r in rows:
    lines.append(f"row {r}: fill={st[r].count('1')}/36 bits={st[r]}")
open(os.path.join(ROOT, "results", "phaseB_pilot_rows.txt"), "w").write("\n".join(lines))
print("\n".join(lines))
