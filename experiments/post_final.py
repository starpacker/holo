"""Last link of the unattended chain: after post_chain_E.log ends with DONE, run phaseE2_evaluate.py and refresh the manifest.
Log: results/post_final.log (ends with DONE). Makes no decision."""
import os
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
W = r"C:\holo\results\post_chain_E.log"
LOG = r"C:\holo\results\post_final.log"
while not (os.path.exists(W) and "DONE" in open(W, errors="ignore").read()):
    time.sleep(120)
with open(LOG, "w", encoding="utf-8") as f:
    f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "start\n")
    f.flush()
    subprocess.run([PY, r"C:\holo\experiments\phaseE2_evaluate.py"], stdout=f, stderr=subprocess.STDOUT)
    subprocess.run([PY, r"C:\holo\experiments\make_manifest.py"], stdout=f, stderr=subprocess.STDOUT,
                   env=dict(os.environ, PYTHONPATH=r"C:\holo\.pydeps"))
    f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "DONE\n")
