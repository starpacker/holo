"""Phase E option D: after the stage-2 evaluation (post_batch_s2.log ends with DONE), run the y-polarised (pol 90) FDTD session
for devices B3, B0, B1 one after another, analyse each, then refresh the manifest. Log: results/post_chain_phaseE_ypol.log.
Each session is about 4 h. Ledger rows (config phaseE, id <name>_pol90) are written by phaseE_supercell.py, also on timeout.
"""
import os
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
S2 = r"C:\holo\results\post_batch_s2.log"
LOG = r"C:\holo\results\post_chain_phaseE_ypol.log"
SC = r"C:\holo\experiments\phaseE_supercell.py"


def log(s):
    open(LOG, "a", encoding="utf-8").write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")


log("waiting for stage-2 evaluation")
while not (os.path.exists(S2) and "DONE" in open(S2, errors="ignore").read()):
    time.sleep(60)
log("stage 2 done, starting y-pol runs")
for n in ("B3", "B0", "B1"):
    r = subprocess.run([PY, SC, "run", r"C:\holo\results\phaseE_devices\DEVICE_%s.json" % n, n, "90"], capture_output=True, text=True)
    log("run %s pol90 rc=%d %s" % (n, r.returncode, (r.stdout + r.stderr).strip()[-300:]))
    r = subprocess.run([PY, SC, "analyse", n], capture_output=True, text=True)
    log("analyse %s rc=%d\n%s%s" % (n, r.returncode, r.stdout, r.stderr[-400:]))
env = dict(os.environ, PYTHONPATH=r"C:\holo\.pydeps")
r = subprocess.run([PY, r"C:\holo\experiments\make_manifest.py"], capture_output=True, text=True, env=env)
log("manifest rc=%d %s" % (r.returncode, r.stdout.strip()))
log("DONE")
