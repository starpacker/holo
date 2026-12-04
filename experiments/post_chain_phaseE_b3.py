"""Wait for post_batch_s1.log to contain DONE (solver idle), then run the Phase E B3 supercell once and analyse it.

Only B3 is chained so that the supercell cost is measured on an idle solver before B0/B1 are launched.
Writes results/post_chain_phaseE_b3.log. Makes no decisions.
"""
import os
import subprocess
import time

PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
SC = r"C:\holo\experiments\phaseE_supercell.py"
WAIT = r"C:\holo\results\post_batch_s1.log"
LOG = r"C:\holo\results\post_chain_phaseE_b3.log"


def done():
    if not os.path.exists(WAIT):
        return False
    return "DONE" in open(WAIT, errors="replace").read()


while not done():
    time.sleep(60)
with open(LOG, "w") as f:
    f.write("start %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    f.flush()
    subprocess.run([PY, SC, "run", r"C:\holo\results\phaseE_devices\DEVICE_B3.json", "B3"], stdout=f, stderr=subprocess.STDOUT)
    subprocess.run([PY, SC, "analyse", "B3"], stdout=f, stderr=subprocess.STDOUT)
    f.write("DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
