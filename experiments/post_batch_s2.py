"""Wait for all 96 b2_designs ledger rows (stage 1 + stage 2), then run the pre-declared evaluation on all 12+12 targets and refresh the manifest.
Writes results/post_batch_s2.log. Makes no decision; Gate B is applied by reading the output.
"""
import csv
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
LEDGER = r"C:\holo\results\fdtd_ledger.csv"
LOG = r"C:\holo\results\post_batch_s2.log"


def rows():
    with open(LEDGER, newline="") as f:
        return [r for r in csv.DictReader(f) if r["config_name"] == "b2_designs"]


while len(rows()) < 96:
    time.sleep(60)
rs = rows()
with open(LOG, "w") as f:
    f.write("rows %d, failed %d\n" % (len(rs), sum(r["ok"] != "True" for r in rs)))
    f.write("EM hours stage 1+2: %.3f\n" % sum(float(r["em_job_hours"]) for r in rs))
    f.flush()
    subprocess.run([PY, r"C:\holo\experiments\phaseB_evaluate.py", "b2_designs", "12"], stdout=f, stderr=subprocess.STDOUT)
    f.write("\n--- evaluation done ---\n")
    f.flush()
    subprocess.run([PY, r"C:\holo\experiments\make_manifest.py"], stdout=f, stderr=subprocess.STDOUT,
                   env=dict(__import__("os").environ, PYTHONPATH=r"C:\holo\.pydeps"))
    f.write("DONE\n")
