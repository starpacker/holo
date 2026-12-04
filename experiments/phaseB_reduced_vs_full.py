"""Phase B1: check that the reduced 2-run template (forward incidence only) reproduces
columns 1-8 of the full 4-run template on dataset row 0.

Full:    results/fdtd_pilot/run0/single_data.txt   (103 x 16 complex)
Reduced: results/fdtd_cache/b0adbe09a64b87fa/single_data.txt (103 x 8 complex)
Output:  results/phaseB_reduced_vs_full.txt
"""
import numpy as np

FULL = r"C:\holo\results\fdtd_pilot\run0\single_data.txt"
RED = r"C:\holo\results\fdtd_cache\b0adbe09a64b87fa\single_data.txt"
OUT = r"C:\holo\results\phaseB_reduced_vs_full.txt"


def load(path):
    lines = [l for l in open(path, encoding="utf-8", errors="ignore").read().split("\n") if l.strip()]
    pix = lines[0].split()
    arr = np.array([[complex(t.replace("i", "j")) for t in l.split()] for l in lines[1:]])
    return pix, arr


pf, A = load(FULL)
pr, B = load(RED)
out = [f"full shape {A.shape}, reduced shape {B.shape}, same pixels: {pf == pr}"]
ncol = min(A.shape[1], B.shape[1])
d = np.abs(A[:, :ncol] - B[:, :ncol])
out.append(f"compared columns 1-{ncol}: max|diff|={d.max():.4g}, mean|diff|={d.mean():.4g}, "
           f"max|full|={np.abs(A[:, :ncol]).max():.4g}")
for c in range(ncol):
    out.append(f"col {c + 1}: rms diff={np.sqrt(np.mean(d[:, c] ** 2)):.3g}, rms full={np.sqrt(np.mean(np.abs(A[:, c]) ** 2)):.3g}")
open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
