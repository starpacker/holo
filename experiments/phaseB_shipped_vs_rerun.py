"""Does the repository solver setup reproduce the shipped fdtd/single_data.txt? (no new EM cost)
Shipped file pixel list equals the 6x6-flat-index mapping of row 0, which is the `reduced_check` run (wrong mapping, but identical geometry request)."""
import os
import sys
import numpy as np
sys.path.insert(0, r"C:\holo\experiments")
import fdtd_encode as fe

ROOT = r"C:\holo"
def load(path):
    lines = open(path).read().splitlines()
    return np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines if len(l.split()) == 16])

ship = load(os.path.join(ROOT, "fdtd", "single_data.txt"))
rerun = fe.load_key(fe.ledger("reduced_check")["row0"])
g8 = fe.load_key(fe.ledger("grid8_check")["row0"])
out = ["shipped shape %s rerun shape %s" % (ship.shape, rerun.shape)]
cols = slice(0, 8)
d = ship[:, cols] - rerun[:, cols]
out.append("shipped vs rerun (same geometry request), cols 1-8: RMS diff %.4g, RMS shipped %.4g, rel %.4g" %
           (np.sqrt(np.mean(abs(d) ** 2)), np.sqrt(np.mean(abs(ship[:, cols]) ** 2)), np.sqrt(np.mean(abs(d) ** 2)) / np.sqrt(np.mean(abs(ship[:, cols]) ** 2))))
d2 = ship[:, cols] - g8[:, cols]
out.append("shipped vs grid8 row0: RMS diff %.4g (rel %.4g)" % (np.sqrt(np.mean(abs(d2) ** 2)), np.sqrt(np.mean(abs(d2) ** 2)) / np.sqrt(np.mean(abs(ship[:, cols]) ** 2))))
rule = fe.load_rule()
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])
for name, arr in (("shipped", ship), ("rerun_wrongmap", rerun), ("grid8", g8)):
    e = fe.encode(arr, rule)[0]
    out.append("%s encoded vs label row0: RMSE %.4f" % (name, np.sqrt(np.mean((e - Y[0]) ** 2))))
# shipped file backward columns present?
out.append("shipped cols 9-16 RMS %.4g" % np.sqrt(np.mean(abs(ship[:, 8:]) ** 2)))
print("\n".join(out))
open(os.path.join(ROOT, "results", "phaseB_shipped_vs_rerun.txt"), "w").write("\n".join(out) + "\n")
