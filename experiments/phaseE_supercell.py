"""Phase E: 4x4 periodic supercell (D = 1.92 um) in the repository FDTD project, with order-resolved reflected efficiency.

Usage:
  python phaseE_supercell.py run     DEVICE.json NAME     # builds job.lsf, runs FDTD (x- and y-polarised incidence), logs EM hours
  python phaseE_supercell.py analyse NAME                 # order decomposition from the saved monitor fields

DEVICE.json: {"cells": [36-char bit string] * 16}, cell index = 4*i + j, i along x, j along y.
Geometry convention (same as fdtd_batch.py --grid8): 6x6 bit k (row r = k // 6, col c = k % 6) -> pixel centre
x = cell_x + (-210 + 60*(r+1)) nm, y = cell_y + (-210 + 60*(c+1)) nm, 60x60 nm, z 0..30 nm, Au (Gold) - Palik.
The .fsp already has periodic x/y boundaries and PML in z (reports/fsp_settings.md). Only spans are changed here.
Source: same as the unit-cell template (z = 260 nm, Backward); front_monitor (z = 300 nm) records the field returned upward.
Efficiency of an order = |transmission(front_monitor)| (solver-normalised, fraction of source power) times the
share of that order in the plane-wave power sum (|E|^2 * kz/k) over all propagating orders |m|,|n| <= 4.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

EXE = r"C:\Program Files\Lumerical\v241\bin\fdtd-solutions.exe"
SRC = r"C:\holo\fdtd\Double-sided.fsp"
OUT = r"C:\holo\results\phaseE"
LEDGER = r"C:\holo\results\fdtd_ledger.csv"
D = 1.92e-6
CELL = 480e-9
CHANNELS = [  # name, wavelength nm, incident pol angle (deg), co-pol component, desired order (m, n)
    ("670_xx_(+1,0)", 670, 0, "Ex", (1, 0)),
    ("670_yy_(-1,0)", 670, 90, "Ey", (-1, 0)),
    ("800_xx_(0,+1)", 800, 0, "Ex", (0, 1)),
    ("800_yy_(0,-1)", 800, 90, "Ey", (0, -1)),
]


def build_lsf(cells, d, pols=(0, 90)):
    L = ["switchtolayout;", 'for(i=0:63){setnamed("structures::rectangle"+num2str(i),"enabled",0);}']
    L.append("D=%g;" % D)
    for n in ("Au_substrate", "SiO2", "Si"):
        L.append('setnamed("%s","x span",2.4e-6); setnamed("%s","y span",2.4e-6);' % (n, n))
    L.append('setnamed("FDTD","x span",D); setnamed("FDTD","y span",D);')
    L.append('setnamed("mesh","x span",D); setnamed("mesh","y span",D);')
    for m in ("front_monitor", "back_monitor"):
        L.append('setnamed("%s","x span",D); setnamed("%s","y span",D);' % (m, m))
    L.append('setnamed("source","z",0.26e-6); setnamed("source","direction","Backward");')
    L.append('setnamed("source","x span",2.2e-6); setnamed("source","y span",2.2e-6);')
    k = 0
    for ci, bits in enumerate(cells):
        i, j = divmod(ci, 4)
        cx = -D / 2 + CELL / 2 + i * CELL
        cy = -D / 2 + CELL / 2 + j * CELL
        for b, ch in enumerate(bits):
            if ch != "1":
                continue
            r, c = divmod(b, 6)
            x = cx + (-210 + 60 * (r + 1)) * 1e-9
            y = cy + (-210 + 60 * (c + 1)) * 1e-9
            L.append('addrect; set("name","sc%d"); set("x",%.6e); set("y",%.6e); set("x span",60e-9); set("y span",60e-9); '
                     'set("z min",0); set("z max",30e-9); set("material","Au (Gold) - Palik");' % (k, x, y))
            k += 1
    for pol in pols:
        L.append('switchtolayout; setnamed("source","polarization angle",%d); run;' % pol)
        L.append('x=getdata("front_monitor","x"); y=getdata("front_monitor","y"); f=getdata("front_monitor","f");')
        L.append('Ex=pinch(getdata("front_monitor","Ex")); Ey=pinch(getdata("front_monitor","Ey")); Ez=pinch(getdata("front_monitor","Ez"));')
        L.append('Tr=transmission("front_monitor");')
        L.append('matlabsave("%s/pol%d.mat",x,y,f,Ex,Ey,Ez,Tr);' % (d.replace("\\", "/"), pol))
    L.append('write("%s/done.txt","ok");' % d.replace("\\", "/"))
    return "\n".join(L) + "\n", k


def run(dev, name, pols=(0, 90), tag=""):
    """One FDTD session per call. pols selects the incident polarisations in this session (default both).
    Timeout is 5 h per polarisation. A ledger row is always written, also after a timeout (ok=False)."""
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    cells = json.load(open(dev))["cells"]
    assert len(cells) == 16 and all(len(c) == 36 for c in cells)
    lsf, nrect = build_lsf(cells, d, pols)
    open(os.path.join(d, "job.lsf"), "w").write(lsf)
    json.dump({"cells": cells, "n_rect": nrect}, open(os.path.join(d, "device.json"), "w"))
    shutil.copy2(SRC, os.path.join(d, "dev.fsp"))
    done = os.path.join(d, "done.txt")
    if os.path.exists(done):
        os.remove(done)
    t0 = time.time()
    try:
        r = subprocess.run([EXE, "dev.fsp", "-nw", "-run", "job.lsf"], cwd=d, capture_output=True, text=True, timeout=5 * 3600 * len(pols))
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "TIMEOUT"
    dt = time.time() - t0
    ok = os.path.exists(done)
    if ok:
        os.remove(os.path.join(d, "dev.fsp"))
    with open(LEDGER, "a", newline="") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "phaseE", name + tag, "-", rc, ok, "%.1f" % dt, "%.4f" % (dt / 3600)])
    print(name, "rc", rc, "ok", ok, "n_rect", nrect, "pols", pols, "wall_s %.0f" % dt)


def _load_slice(h, k, fi):
    """Read one frequency slice of a MATLAB v7.3 (HDF5) complex array. HDF5 axes are reversed: (f, y, x) -> (x, y)."""
    a = h[k][fi]
    return (a["real"] + 1j * a["imag"]).T


def analyse(name):
    import h5py
    d = os.path.join(OUT, name)
    res, lines = {}, []
    for pol in (0, 90):
        path = os.path.join(d, "pol%d.mat" % pol)
        if not os.path.exists(path):
            lines.append("pol%d.mat missing (solver run did not finish this polarisation): channels with incident angle %d not evaluated" % (pol, pol))
            continue
        h = h5py.File(path, "r")
        x, y, f = (np.ravel(h[k][()]) for k in ("x", "y", "f"))
        Tr = np.abs(np.ravel(h["Tr"][()]))
        for cn, wl, p, comp, (mm, nn) in CHANNELS:
            if p != pol:
                continue
            fi = int(np.argmin(np.abs(f - 299792458.0 / (wl * 1e-9))))
            E = {k: _load_slice(h, k, fi)[:, :, None] for k in ("Ex", "Ey", "Ez")}
            fi_local = fi
            fi = 0
            lam = 299792458.0 / f[fi_local]
            tab = {}
            tot = 0.0
            for a in range(-4, 5):
                for b in range(-4, 5):
                    s = 1 - (lam * a / D) ** 2 - (lam * b / D) ** 2
                    if s <= 0:
                        continue
                    ph = np.exp(-2j * np.pi * (a * x[:, None] + b * y[None, :]) / D)
                    amp = {k: np.trapz(np.trapz(E[k][:, :, fi] * ph, y, axis=1), x) / D ** 2 for k in E}
                    kz = np.sqrt(s)
                    tot += sum(abs(amp[k]) ** 2 for k in amp) * kz
                    tab[(a, b)] = abs(amp[comp]) ** 2 * kz
            eff = {k: float(Tr[fi] * v / tot) for k, v in tab.items()}
            want = eff[(mm, nn)]
            best = max(eff, key=eff.get)
            res[cn] = {"wl_nm": wl, "total_reflected": float(Tr[fi]), "desired_order_eff": want,
                       "strongest_copol_order": list(best), "strongest_eff": eff[best],
                       "desired_is_strongest": best == (mm, nn), "gate_1pct": bool(want >= 0.01 and best == (mm, nn)),
                       "zero_order_eff": eff.get((0, 0), 0.0)}
            lines.append("%s: R_total %.3f desired %.4f strongest %s %.4f zero-order %.4f gate %s" % (
                cn, Tr[fi], want, best, eff[best], eff.get((0, 0), 0.0), res[cn]["gate_1pct"]))
    json.dump(res, open(os.path.join(d, "efficiency.json"), "w"), indent=1)
    open(os.path.join(d, "efficiency.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        # optional 4th argument: polarisation list such as "90" (default "0,90")
        pl = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 90)
        run(sys.argv[2], sys.argv[3], pl, "" if len(pl) == 2 else "_pol" + "_".join(str(p) for p in pl))
    else:
        analyse(sys.argv[2])
