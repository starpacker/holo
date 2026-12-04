"""Phase A schema check (read-only on raw data).

1. Test whether dataset/opr_*.txt pairs lie on the sin/cos unit circle.
2. Find the dataset sample matching fdtd/single_data.txt (pixel list) and compare
   phases computed from the FDTD output with the stored dataset values.
Outputs a text summary to results/phaseA_schema_check.txt.
"""
import os
import numpy as np

ROOT = r"C:\holo"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
out_lines = []


def log(s=""):
    print(s)
    out_lines.append(s)


def load(wl):
    return np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{wl}.txt"), dtype=np.float64)


opr = {wl: load(wl) for wl in (530, 670, 800)}
for wl, a in opr.items():
    log(f"opr_{wl}: shape={a.shape} min={a.min():.6f} max={a.max():.6f}")

# 1. unit circle test: for each pair (u,v) -> (2u-1)^2+(2v-1)^2 should be 1
for wl, a in opr.items():
    u, v = a[:, 0::2], a[:, 1::2]
    r2 = (2 * u - 1) ** 2 + (2 * v - 1) ** 2
    log(f"opr_{wl}: pair radius^2 mean={r2.mean():.6f} std={r2.std():.6f} "
        f"min={r2.min():.6f} max={r2.max():.6f}")

# 2. match single_data.txt
with open(os.path.join(ROOT, "fdtd", "single_data.txt")) as f:
    lines = f.read().splitlines()
pix = [int(x) for x in lines[0].split()]
log(f"single_data pixel_index={pix}")
bits = ["0"] * 36
for p in pix:
    bits[p - 1] = "1"
target = "".join(bits)
log(f"expected 36-bit string (1-based flat index) = {target}")
with open(os.path.join(ROOT, "dataset", "st_36.txt")) as f:
    st = [l.strip() for l in f]
idx = [i for i, s in enumerate(st) if s == target]
log(f"matching dataset rows: {idx}")

data = np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines[1:]],
                dtype=np.complex128)
log(f"FDTD data shape={data.shape}")


def fdtd_val(wl_idx, poli=10):
    row = data[wl_idx]
    T = np.array([[row[0], row[2]], [row[3], row[1]]])
    vals = []
    for i in range(poli):
        A = np.array([np.cos(i / poli * np.pi), np.sin(i / poli * np.pi)])
        vals.append(A @ T @ A.T)
    return np.array(vals)


if idx:
    n = idx[0]
    for wl in (530, 670, 800):
        vals = fdtd_val(wl // 10 - 52)
        ph = np.angle(vals)
        ds = opr[wl][n]
        cand = {
            "(sin,cos)": np.stack([np.sin(ph) / 2 + 0.5, np.cos(ph) / 2 + 0.5], 1).ravel(),
            "(cos,sin)": np.stack([np.cos(ph) / 2 + 0.5, np.sin(ph) / 2 + 0.5], 1).ravel(),
        }
        for k, c in cand.items():
            log(f"wl={wl} {k}: MAE vs dataset = {np.mean(np.abs(c - ds)):.6f}")
        log(f"wl={wl} |val| = {np.round(np.abs(vals), 4).tolist()}")
else:
    log("No dataset row matches single_data.txt pixel list; cannot compare directly.")

with open(os.path.join(ROOT, "results", "phaseA_schema_check.txt"), "w") as f:
    f.write("\n".join(out_lines) + "\n")
