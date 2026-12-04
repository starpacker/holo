"""Wait for the 48 stage-1 b2_designs ledger rows, then run the pre-declared evaluation once and refresh the manifest.
Writes results/post_batch_s1.log. Does not make any decision; Gate B is applied by a human/agent reading the output.
"""
import csv
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
LEDGER = r"C:\holo\results\fdtd_ledger.csv"
LOG = r"C:\holo\results\post_batch_s1.log"


def rows():
    with open(LEDGER, newline="") as f:
        return [r for r in csv.DictReader(f) if r["config_name"] == "b2_designs"]


while len(rows()) < 48:
    time.sleep(60)
rs = rows()
with open(LOG, "w") as f:
    f.write("rows %d, failed %d\n" % (len(rs), sum(r["ok"] != "True" for r in rs)))
    f.write("EM hours stage 1: %.3f\n" % sum(float(r["em_job_hours"]) for r in rs))
    f.flush()
    subprocess.run([PY, r"C:\holo\experiments\phaseB_evaluate.py", "b2_designs", "6"], stdout=f, stderr=subprocess.STDOUT)
    subprocess.run([PY, r"C:\holo\experiments\make_manifest.py"], stdout=f, stderr=subprocess.STDOUT)
    f.write("DONE\n")
