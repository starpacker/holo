"""Phase A: search for the conversion that maps fdtd/single_data.txt to dataset row 0.

Only row 0 is used as ground truth, since single_data.txt is the FDTD output for that row.
We scan a small set of hypotheses (wavelength index offset, which 4 columns form T, T layout,
conjugation, polarization-angle convention, phase vs other encodings) and report the MAE
against dataset row 0. Hypotheses are fixed in advance; nothing is tuned on other rows.
Writes results/phaseA_decode_encoding.txt.
"""
import itertools
import os
import numpy as np

ROOT = r"C:\holo"
lines = open(os.path.join(ROOT, "fdtd", "single_data.txt")).read().splitlines()
data = np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines[1:]])
y0 = np.concatenate([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), max_rows=1)
                     for w in (530, 670, 800)])
out = []


def log(s=""):
    print(s)
    out.append(s)


def enc(ph, order):
    a, b = (np.sin(ph), np.cos(ph)) if order == "sc" else (np.cos(ph), np.sin(ph))
    return np.stack([a / 2 + .5, b / 2 + .5], 1).ravel()


# column groups (0-based) of the 16 columns; the lsf comment says
# front/back monitors x forward/backward incidence x (xx, yy, xy, yx)
groups = {f"cols{g*4}-{g*4+3}": list(range(g * 4, g * 4 + 4)) for g in range(4)}
layouts = {
    "T=[[0,2],[3,1]]": lambda r: np.array([[r[0], r[2]], [r[3], r[1]]]),
    "T=[[0,3],[2,1]]": lambda r: np.array([[r[0], r[3]], [r[2], r[1]]]),
    "T=[[0,1],[2,3]]": lambda r: np.array([[r[0], r[1]], [r[2], r[3]]]),
}
results = []
for off in (-1, 0, 1):
    for gname, cols in groups.items():
        for lname, lay in layouts.items():
            for conj in (False, True):
                for poli_dir in ("A.T.A", "A.T.A_rot"):
                    for order in ("sc", "cs"):
                        for neg in (False, True):
                            ys = []
                            for wl in (530, 670, 800):
                                row = data[wl // 10 - 52 + off][cols]
                                T = lay(row)
                                if conj:
                                    T = np.conj(T)
                                ph = []
                                for i in range(10):
                                    th = i / 10 * np.pi
                                    A = np.array([np.cos(th), np.sin(th)])
                                    if poli_dir == "A.T.A":
                                        v = A @ T @ A.T
                                    else:
                                        B = np.array([-np.sin(th), np.cos(th)])
                                        v = B @ T @ A.T
                                    ph.append(np.angle(v) * (-1 if neg else 1))
                                ys.append(enc(np.array(ph), order))
                            y = np.concatenate(ys)
                            results.append((np.mean(np.abs(y - y0)), off, gname, lname, conj,
                                            poli_dir, order, neg))
results.sort(key=lambda t: t[0])
log(f"hypotheses tested: {len(results)}; reference: random-pair expectation ~0.3-0.45")
for r in results[:10]:
    log("MAE=%.4f off=%d %s %s conj=%s %s %s neg=%s" % r)
log(f"worst MAE={results[-1][0]:.4f}, median={np.median([r[0] for r in results]):.4f}")
open(os.path.join(ROOT, "results", "phaseA_decode_encoding.txt"), "w").write("\n".join(out) + "\n")
