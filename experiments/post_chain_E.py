"""Option E FDTD: after the y-polarised chain finished (post_chain_phaseE_ypol.log ends with DONE), simulate the simplified-method
designs (design_patterns_E.json: B4 = ensemble + SHA, B5 = B4 + RMSE-only steepest search; 47 unique new patterns, about 3 h)
with the same solver flags as stage 1 and 2 (--reduced --grid8), under config name b2_designs_E. Log: results/post_chain_E.log.
Evaluation is done afterwards by experiments/phaseE2_evaluate.py (written after the data exist; no decision is made here).
"""
import os
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
Y = r"C:\holo\results\post_chain_phaseE_ypol.log"
LOG = r"C:\holo\results\post_chain_E.log"


def log(s):
    open(LOG, "a", encoding="utf-8").write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")


log("waiting for y-pol chain")
while not (os.path.exists(Y) and "DONE" in open(Y, errors="ignore").read()):
    time.sleep(60)
log("starting option E batch")
with open(r"C:\holo\results\batch_E.txt", "w") as o, open(r"C:\holo\results\batch_E.err", "w") as e:
    r = subprocess.run([PY, r"C:\holo\experiments\fdtd_batch.py", r"C:\holo\experiments\design_patterns_E.json", "b2_designs_E",
                        "--reduced", "--grid8"], stdout=o, stderr=e)
log("batch rc=%d" % r.returncode)
log("DONE")
