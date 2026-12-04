"""Unattended chain: after post_chain_phaseE_b3.log shows DONE, run the B0, B1, B2 supercells (baselines for Gate E),
analyse each, then regenerate figures and the manifest. Stops launching new supercells when the cumulative EM ledger
would exceed the budget guard (20 job-hours of the 24 h cap). Writes results/post_chain_phaseE_rest.log (ends with DONE).
"""
import csv
import os
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
R = r"C:\holo\results"
LOG = os.path.join(R, "post_chain_phaseE_rest.log")
GUARD_H = 20.0


def log(s):
    with open(LOG, "a") as f:
        f.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), s))


def hours():
    with open(os.path.join(R, "fdtd_ledger.csv")) as f:
        return sum(float(r["em_job_hours"]) for r in csv.DictReader(f))


def wait_for(path, token):
    while True:
        if os.path.exists(path) and token in open(path).read():
            return
        time.sleep(30)


def sh(args):
    r = subprocess.run(args, capture_output=True, text=True)
    log("%s rc=%d %s" % (" ".join(args[-3:]), r.returncode, (r.stdout + r.stderr)[-400:].replace("\n", " | ")))


wait_for(os.path.join(R, "post_chain_phaseE_b3.log"), "DONE")
log("B3 chain finished; cumulative EM hours %.2f" % hours())
for name in ("B0", "B1", "B2"):
    h = hours()
    if h > GUARD_H:
        log("SKIP %s: cumulative %.2f h exceeds guard %.1f h" % (name, h, GUARD_H))
        continue
    sh([PY, r"C:\holo\experiments\phaseE_supercell.py", "run", os.path.join(R, "phaseE_devices", "DEVICE_%s.json" % name), name])
    sh([PY, r"C:\holo\experiments\phaseE_supercell.py", "analyse", name])
sh([PY, r"C:\holo\figures\make_figures.py"])
sh([PY, r"C:\holo\experiments\make_manifest.py"])
log("DONE cumulative EM hours %.2f" % hours())
