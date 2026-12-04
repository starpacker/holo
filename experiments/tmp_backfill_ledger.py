"""One-off: backfill ledger rows for the Phase E runs whose Python wrapper hit its 6 h timeout before writing a row.
Wall times are reconstructed from the chain logs (B3: 00:36:09 -> 08:18:33; B0: 08:18:55 -> 16:12:46). ok=False: only pol0.mat was produced."""
import csv, os
P = r"C:\holo\results\fdtd_ledger.csv"
rows = [["2026-12-03 08:18:33", "phaseE", "B3", "-", 1, False, "27744.0", "7.7067"],
        ["2026-12-03 16:12:46", "phaseE", "B0", "-", 1, False, "28431.0", "7.8975"]]
txt = open(P, newline="").read()
if "phaseE" in txt:
    raise SystemExit("phaseE rows already present; not appending")
with open(P, "a", newline="") as f:
    if not txt.endswith("\n"):
        f.write("\r\n")
    w = csv.writer(f)
    for r in rows:
        w.writerow(r)
t = list(csv.DictReader(open(P, newline="")))
print("rows", len(t), "cum EM h", round(sum(float(r["em_job_hours"]) for r in t if r["em_job_hours"]), 4))
print([ (r["config_name"], r["id"]) for r in t if r["config_name"] == "phaseE"])
