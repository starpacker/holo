"""Wait for B1 pol0.mat to be fully written, then stop the solver (budget cap: cumulative EM hours would exceed 24 h
if the y-polarised run were allowed to proceed) and append an honest ledger row."""
import csv, os, subprocess, time, datetime
D = r"C:\holo\results\phaseE\B1"
P = os.path.join(D, "pol0.mat")
LEDGER = r"C:\holo\results\fdtd_ledger.csv"
START = datetime.datetime(2026, 12, 3, 16, 12, 46)
LOG = r"C:\holo\results\watch_b1.log"


def log(s):
    open(LOG, "a").write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")


log("watch start")
while True:
    if os.path.exists(P):
        s1 = os.path.getsize(P)
        time.sleep(30)
        s2 = os.path.getsize(P)
        if s1 == s2 and s2 > 700_000_000:
            break
    time.sleep(30)
log("pol0.mat complete, size %d" % s2)
time.sleep(5)
subprocess.run(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'phaseE_supercell.py run .*DEVICE_B1' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; "
                "Get-Process fdtd-solutions,fdtd-engine-msmpi -ErrorAction SilentlyContinue | Stop-Process -Force"])
dt = (datetime.datetime.now() - START).total_seconds()
with open(LEDGER, "a", newline="") as f:
    csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "phaseE", "B1", "-", 1, False, "%.1f" % dt, "%.4f" % (dt / 3600)])
log("stopped solver, ledger row appended, wall_s %.0f" % dt)
log("DONE")
