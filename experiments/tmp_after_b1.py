"""After tmp_watch_b1.py logs DONE: analyse B1 (x-polarised channels) and refresh the manifest. Log: results/after_b1.log"""
import os, subprocess, time
PY = r"C:\ProgramData\anaconda3\envs\mappo\python.exe"
W = r"C:\holo\results\watch_b1.log"
LOG = r"C:\holo\results\after_b1.log"


def log(s):
    open(LOG, "a", encoding="utf-8").write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")


log("waiting")
while not (os.path.exists(W) and "DONE" in open(W).read()):
    time.sleep(60)
r = subprocess.run([PY, r"C:\holo\experiments\phaseE_supercell.py", "analyse", "B1"], capture_output=True, text=True)
log("analyse B1 rc=%d\n%s%s" % (r.returncode, r.stdout, r.stderr[-800:]))
env = dict(os.environ, PYTHONPATH=r"C:\holo\.pydeps")
r = subprocess.run([PY, r"C:\holo\experiments\make_manifest.py"], capture_output=True, text=True, env=env)
log("manifest rc=%d %s" % (r.returncode, r.stdout.strip()))
log("DONE")
