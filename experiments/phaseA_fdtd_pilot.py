"""Phase A: FDTD license / timing pilot.

Copies the existing FDTD project to results/fdtd_pilot/run0 (originals untouched),
runs the unmodified template (dataset row 0 pattern) headless and records the
wall-clock time, return code and output size. Hard timeout is set by argv[1] seconds.
"""
import os
import shutil
import subprocess
import sys
import time

EXE = r"C:\Program Files\Lumerical\v241\bin\fdtd-solutions.exe"
SRC = r"C:\holo\fdtd"
DST = r"C:\holo\results\fdtd_pilot\run0"
timeout = int(sys.argv[1]) if len(sys.argv) > 1 else 1800

os.makedirs(DST, exist_ok=True)
for name in ("Double-sided.fsp", "Double-sided_template.lsf"):
    shutil.copy2(os.path.join(SRC, name), os.path.join(DST, name))

t0 = time.time()
try:
    p = subprocess.run(
        [EXE, "Double-sided.fsp", "-nw", "-run", "Double-sided_template.lsf"],
        cwd=DST, capture_output=True, text=True, timeout=timeout)
    rc, out, err = p.returncode, p.stdout, p.stderr
except subprocess.TimeoutExpired as e:
    rc, out, err = "TIMEOUT", str(e.stdout), str(e.stderr)
dt = time.time() - t0

with open(os.path.join(DST, "pilot_log.txt"), "w", encoding="utf-8") as f:
    f.write(f"returncode={rc}\nwall_seconds={dt:.1f}\n")
    f.write("---stdout---\n" + (out or "") + "\n---stderr---\n" + (err or "") + "\n")
out_path = os.path.join(DST, "single_data.txt")
size = os.path.getsize(out_path) if os.path.exists(out_path) else -1
print(f"returncode={rc} wall_seconds={dt:.1f} single_data_bytes={size}")
