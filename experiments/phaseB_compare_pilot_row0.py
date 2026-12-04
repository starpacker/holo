"""Phase B1 pilot check: compare the fresh FDTD run of dataset row 0 against the
older fdtd/single_data.txt (same pattern, produced earlier by the authors).

Outputs results/phaseB_compare_pilot_row0.txt. Nothing in fdtd/ is modified.
"""
import numpy as np

OLD = r"C:\holo\fdtd\single_data.txt"
NEW = r"C:\holo\results\fdtd_pilot\run0\single_data.txt"
OUT = r"C:\holo\results\phaseB_compare_pilot_row0.txt"


def load(path):
    lines = [l for l in open(path, encoding="utf-8", errors="ignore").read().split("\n") if l.strip()]
    pix = lines[0].split()
    rows = []
    for l in lines[1:]:
        toks = l.split()
        rows.append(toks)
    return pix, rows


def parse_complex(tok):
    return complex(tok.replace("i", "j"))


out = []
po, ro = load(OLD)
pn, rn = load(NEW)
out.append(f"old: pixels={po} n_rows={len(ro)} n_cols_first_row={len(ro[0])}")
out.append(f"new: pixels={pn} n_rows={len(rn)} n_cols_first_row={len(rn[0])}")
out.append(f"first row old (first 6 tokens): {ro[0][:6]}")
out.append(f"first row new (first 6 tokens): {rn[0][:6]}")

if po == pn and len(ro) == len(rn) and len(ro[0]) == len(rn[0]):
    try:
        A = np.array([[parse_complex(t) for t in r] for r in ro])
        B = np.array([[parse_complex(t) for t in r] for r in rn])
        out.append(f"parsed complex arrays: old {A.shape}, new {B.shape}")
        d = np.abs(A - B)
        scale = np.abs(A).max()
        out.append(f"max |old|={scale:.4g}  max |old-new|={d.max():.4g}  mean |old-new|={d.mean():.4g}")
        out.append(f"relative max difference = {d.max() / scale:.4g}")
        for c in range(min(4, A.shape[1])):
            out.append(f"col {c}: rms diff = {np.sqrt(np.mean(d[:, c] ** 2)):.4g}, rms old = {np.sqrt(np.mean(np.abs(A[:, c]) ** 2)):.4g}")
    except Exception as e:
        out.append(f"complex parse failed: {e!r}")
else:
    out.append("shape or pixel mismatch; no numeric comparison")

open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
