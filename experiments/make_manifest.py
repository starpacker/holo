"""Write results/manifest.csv: SHA256 of key inputs, checkpoints, scripts and result artifacts.

Usage: python make_manifest.py
Large raw FDTD cache directories are listed per file (single_data.txt, meta.json) only.
"""
import csv
import glob
import hashlib
import os
import time

ROOT = r"C:\holo"
OUT = os.path.join(ROOT, "results", "manifest.csv")

PATTERNS = [
    ("input_dataset", "dataset/*.txt"),
    ("input_fdtd", "fdtd/Double-sided_template.lsf"),
    ("input_fdtd", "fdtd/Double-sided_run.lsf"),
    ("input_fdtd", "fdtd/Double-sided.fsp"),
    ("input_fdtd", "fdtd/single_data.txt"),
    ("input_paper", "paper/*.docx"),
    ("input_paper", "paper/*.md"),
    ("input_checkpoint", "4/44033fe50l201.mdl"),
    ("input_checkpoint", "4/forward_best_e50_l205.mdl"),
    ("input_checkpoint", "4/forward_v2_best_e35_l193.mdl"),
    ("input_checkpoint", "4/inverse_best_e160_l317.mdl"),
    ("input_checkpoint", "4/inverse_v2_best_e300_l326.mdl"),
    ("input_checkpoint", "4/inverse_v2_origfwd_best_e130_l315.mdl"),
    ("input_checkpoint", "4/inverse_v3_best_e550_l358.mdl"),
    ("script_experiment", "experiments/*.py"),
    ("script_experiment", "experiments/*.json"),
    ("script_experiment", "experiments/*.yaml"),
    ("report", "reports/*.md"),
    ("result", "results/*.txt"),
    ("result", "results/*.csv"),
    ("script_experiment", "experiments/*.npz"),
    ("result", "results/*.json"),
    ("result", "results/forward_v0_seed20261202/*"),
    ("result", "results/forward_ens/*"),
    ("result", "results/inverse/*"),
    ("result_fdtd", "results/fdtd_cache/*/single_data.txt"),
    ("result_fdtd", "results/fdtd_cache/*/meta.json"),
    ("result_fdtd", "results/fdtd_cache/*/job.lsf"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    seen = set()
    rows = []
    for kind, pat in PATTERNS:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            if p in seen or os.path.abspath(p) == os.path.abspath(OUT) or not os.path.isfile(p):
                continue
            seen.add(p)
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            rows.append([kind, rel, os.path.getsize(p), sha256(p),
                         time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "path", "bytes", "sha256", "mtime"])
        w.writerows(rows)
    print("wrote", len(rows), "rows to", OUT)


if __name__ == "__main__":
    main()
