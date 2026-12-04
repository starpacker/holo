"""Phase B1: pooled search for the FDTD -> dataset-encoding conversion over all cached pilot rows.

Hypothesis grid is the same as phaseA_decode_encoding.py (fixed in advance). Scoring is pooled over
every pilot row found in results/fdtd_ledger.csv, so a hypothesis that matches one row by chance is
penalised. A random-pair null (dataset responses of other rows vs each row) is reported for scale.
Writes results/phaseB_pilot_compare.txt.
"""
import csv
import os
import sys
import numpy as np

ROOT = r"C:\holo"
CFGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["reduced_check", "pilot_ref"]
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "phaseB_pilot_compare.txt"
rows = {}
for r in csv.DictReader(open(os.path.join(ROOT, "results", "fdtd_ledger.csv"))):
    if r["ok"] == "True" and r["id"].startswith("row") and r["config_name"] in CFGS:
        rows[int(r["id"][3:])] = r["key"]
Y = np.concatenate([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt")) for w in ()] or
                   [np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt")) for w in (530, 670, 800)])])
out = []


def log(s=""):
    print(s)
    out.append(s)


def load(key):
    lines = open(os.path.join(ROOT, "results", "fdtd_cache", key, "single_data.txt")).read().splitlines()
    # the file has a blank line, a pixel-index line, then 103 rows of 16 complex columns
    return np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines if len(l.split()) == 16])


data = {k: load(v) for k, v in rows.items()}
log("pilot rows: %s" % sorted(data))
log("FDTD array shape per row: %s" % (next(iter(data.values())).shape,))


def enc(ph, order):
    a, b = (np.sin(ph), np.cos(ph)) if order == "sc" else (np.cos(ph), np.sin(ph))
    return np.stack([a / 2 + .5, b / 2 + .5], -1).reshape(*ph.shape[:-1], -1)


layouts = {
    "T=[[0,2],[3,1]]": lambda r: np.array([[r[0], r[2]], [r[3], r[1]]]),
    "T=[[0,3],[2,1]]": lambda r: np.array([[r[0], r[3]], [r[2], r[1]]]),
    "T=[[0,1],[2,3]]": lambda r: np.array([[r[0], r[1]], [r[2], r[3]]]),
}
res = []
for off in (-1, 0, 1):
    for g in range(2):  # forward incidence only is stored in the reduced template (cols 0-7)
        cols = list(range(g * 4, g * 4 + 4))
        for lname, lay in layouts.items():
            for conj in (False, True):
                for pol in ("AtA", "BtA"):
                    for order in ("sc", "cs"):
                        for neg in (False, True):
                            maes = {}
                            for k, d in data.items():
                                ph = []
                                for wl in (530, 670, 800):
                                    T = lay(d[wl // 10 - 52 + off][cols])
                                    T = np.conj(T) if conj else T
                                    p = []
                                    for i in range(10):
                                        th = i / 10 * np.pi
                                        A = np.array([np.cos(th), np.sin(th)])
                                        B = A if pol == "AtA" else np.array([-np.sin(th), np.cos(th)])
                                        p.append(np.angle(B @ T @ A) * (-1 if neg else 1))
                                    ph.append(p)
                                y = enc(np.array(ph).reshape(1, 3, 10).reshape(3, 10), order)
                                # enc over (3,10) -> (3,20); order of the 60-vector is wl-major, pol, (sin,cos)
                                maes[k] = np.mean(np.abs(y.ravel() - Y[k]))
                            res.append((np.mean(list(maes.values())), off, g, lname, conj, pol, order, neg, maes))
res.sort(key=lambda t: t[0])
log("hypotheses tested: %d" % len(res))
for r in res[:8]:
    log("pooled MAE=%.4f off=%d grp=%d %s conj=%s %s %s neg=%s | per-row %s" %
        (*r[:8], {k: round(v, 3) for k, v in r[8].items()}))
log("median pooled MAE over hypotheses: %.4f" % np.median([r[0] for r in res]))
rng = np.random.default_rng(20261230)
null = [np.mean(np.abs(Y[k] - Y[rng.integers(len(Y))])) for k in data for _ in range(200)]
log("null (random dataset row vs pilot row) MAE: mean %.4f, 5th pct %.4f" % (np.mean(null), np.percentile(null, 5)))
open(os.path.join(ROOT, "results", OUTNAME), "w").write("\n".join(out) + "\n")
