"""Phase B: cached batch FDTD runner (sequential).

Usage: python fdtd_batch.py PATTERNS.json CONFIG_NAME [--mesh N] [--reduced]

PATTERNS.json: list of {"id": str, "bits": "<36 chars of 0/1>"}; pixel (i) of bits -> rectangle i (0-based),
the same convention as fdtd/Double-sided_template.lsf.
Results go to results/fdtd_cache/<key>/ with key = sha1(bits + solver config + template hash).
Existing results are never overwritten; a finished key is skipped (cache hit).
Every executed job is appended to results/fdtd_ledger.csv (wall seconds -> EM job-hours).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time

EXE = r"C:\Program Files\Lumerical\v241\bin\fdtd-solutions.exe"
SRC = r"C:\holo\fdtd"
CACHE = r"C:\holo\results\fdtd_cache"
LEDGER = r"C:\holo\results\fdtd_ledger.csv"
TIMEOUT = 3600


def build_lsf(template_lines, pixels, mesh, reduced):
    lines = list(template_lines)
    # 1-based template lines: 37-54 backward-incidence runs, 65-72 their output columns
    if reduced:
        keep = [l for i, l in enumerate(lines, 1) if not (37 <= i <= 54 or 65 <= i <= 72)]
        lines = keep
    out = []
    for l in lines:
        if l.startswith("pixel_index="):
            l = "pixel_index=[" + ",".join(str(p) for p in pixels) + "];"
        out.append(l)
        if l.startswith('write("single_data.txt","");') and mesh is not None:
            out.append('setnamed("FDTD","mesh accuracy",%d);' % mesh)
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns")
    ap.add_argument("config")
    ap.add_argument("--mesh", type=int, default=None)
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--grid8", action="store_true", help="embed 6x6 bits at offset (1,1) of the 8x8 rectangle grid (idx=8*(r+1)+(c+1)), as in dataset/st.txt")
    a = ap.parse_args()

    tpl_path = os.path.join(SRC, "Double-sided_template.lsf")
    with open(tpl_path, "r", encoding="utf-8") as f:
        tpl = f.read().splitlines()
    tpl_hash = hashlib.sha1("\n".join(tpl).encode()).hexdigest()[:10]
    cfg = {"mesh": a.mesh, "reduced": a.reduced, "template": tpl_hash}
    if a.grid8:
        cfg["grid"] = "8x8_offset11"
    with open(a.patterns, "r", encoding="utf-8") as f:
        pats = json.load(f)
    os.makedirs(CACHE, exist_ok=True)
    new_ledger = not os.path.exists(LEDGER)
    for p in pats:
        bits = p["bits"]
        assert len(bits) == 36 and set(bits) <= {"0", "1"}, p
        key = hashlib.sha1((bits + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:16]
        d = os.path.join(CACHE, key)
        res = os.path.join(d, "single_data.txt")
        if os.path.exists(res) and os.path.exists(os.path.join(d, "DONE")):
            print(p["id"], "cache hit", key, flush=True)
            continue
        os.makedirs(d, exist_ok=True)
        shutil.copy2(os.path.join(SRC, "Double-sided.fsp"), os.path.join(d, "Double-sided.fsp"))
        pixels = [i for i, c in enumerate(bits) if c == "1"]
        if a.grid8:
            pixels = [8 * (i // 6 + 1) + (i % 6 + 1) for i in pixels]
        with open(os.path.join(d, "job.lsf"), "w", encoding="utf-8") as f:
            f.write(build_lsf(tpl, pixels, a.mesh, a.reduced))
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"id": p["id"], "bits": bits, "config": cfg, "config_name": a.config}, f)
        t0 = time.time()
        try:
            r = subprocess.run([EXE, "Double-sided.fsp", "-nw", "-run", "job.lsf"], cwd=d,
                               capture_output=True, text=True, timeout=TIMEOUT)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = "TIMEOUT"
        dt = time.time() - t0
        ok = rc == 0 and os.path.exists(res)
        if ok:
            open(os.path.join(d, "DONE"), "w").write("ok\n")
            try:
                os.remove(os.path.join(d, "Double-sided.fsp"))  # 94 MB per job; inputs are untouched in fdtd/
            except OSError:
                pass
        with open(LEDGER, "a", newline="") as f:
            w = csv.writer(f)
            if new_ledger:
                w.writerow(["time", "config_name", "id", "key", "rc", "ok", "wall_s", "em_job_hours"])
                new_ledger = False
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), a.config, p["id"], key, rc, ok,
                        "%.1f" % dt, "%.4f" % (dt / 3600)])
        print(p["id"], key, "rc", rc, "ok", ok, "wall_s %.0f" % dt, flush=True)


if __name__ == "__main__":
    main()
