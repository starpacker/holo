"""Phase A: identify which dataset row (if any) corresponds to fdtd/single_data.txt.

Two independent routes:
 (a) geometry: try 0/1-based flat index, 8 symmetries (rot/flip, transpose), also st.txt 64-char grid.
 (b) response: encode the FDTD output as sin/cos(phase) and find the nearest dataset rows.
Writes results/phaseA_match_single.txt.
"""
import os
import numpy as np

ROOT = r"C:\holo"
lines = open(os.path.join(ROOT, "fdtd", "single_data.txt")).read().splitlines()
pix = [int(x) for x in lines[0].split()]
data = np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines[1:]])
out = []


def log(s=""):
    print(s)
    out.append(s)


st36 = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt"))]
st64 = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st.txt"))]
d36 = {s: i for i, s in enumerate(st36)}
d64 = {s: i for i, s in enumerate(st64)}


def syms(m):
    for k in range(4):
        r = np.rot90(m, k)
        yield f"rot{k*90}", r
        yield f"rot{k*90}+flipud", np.flipud(r)


# (a) geometry
log(f"pixel_index = {pix}")
for base in (1, 0):
    for n, side, d in ((36, 6, d36), (64, 8, d64)):
        m = np.zeros(n, int)
        ok = True
        for p in pix:
            q = p - base
            if 0 <= q < n:
                m[q] = 1
            else:
                ok = False
        if not ok:
            log(f"base{base} n={n}: index out of range")
            continue
        m = m.reshape(side, side)
        for name, r in syms(m):
            s = "".join(map(str, r.ravel()))
            if s in d:
                log(f"GEOMETRY MATCH base={base} n={n} {name}: row {d[s]}")
        log(f"base{base} n={n}: checked 8 symmetries")

# (b) response
opr = {wl: np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{wl}.txt")) for wl in (530, 670, 800)}
Y = np.concatenate([opr[530], opr[670], opr[800]], axis=1)


def encode(row_idx, poli=10, order="sc"):
    row = data[row_idx]
    T = np.array([[row[0], row[2]], [row[3], row[1]]])
    ph = []
    for i in range(poli):
        A = np.array([np.cos(i / poli * np.pi), np.sin(i / poli * np.pi)])
        ph.append(np.angle(A @ T @ A.T))
    ph = np.array(ph)
    if order == "sc":
        return np.stack([np.sin(ph) / 2 + .5, np.cos(ph) / 2 + .5], 1).ravel()
    return np.stack([np.cos(ph) / 2 + .5, np.sin(ph) / 2 + .5], 1).ravel()


for order in ("sc", "cs"):
    y = np.concatenate([encode(w // 10 - 52, order=order) for w in (530, 670, 800)])
    mae = np.mean(np.abs(Y - y[None]), axis=1)
    best = np.argsort(mae)[:3]
    log(f"response match ({order}): best rows {best.tolist()} MAE {mae[best].round(4).tolist()}; "
        f"median MAE over dataset {np.median(mae):.4f}")
    for b in best[:1]:
        log(f"  best row geometry: {st36[b]}")

open(os.path.join(ROOT, "results", "phaseA_match_single.txt"), "w").write("\n".join(out) + "\n")
