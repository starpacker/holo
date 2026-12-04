import json, subprocess
import numpy as np
d = json.load(open(r"C:\holo\results\inverse\designs_E.json"))
o = json.load(open(r"C:\holo\results\inverse\designs.json"))
f = np.array([k == "feasible" for k in d["kind"]])
for src, ks in ((o, ("B0", "B1", "B2", "B3")), (d, ("B4", "B5"))):
    for k in ks:
        a = np.array(src["surrogate"][k]["cycle_rmse_ens"])
        print(k, "ens-cycle RMSE feasible %.4f design %.4f" % (a[f].mean(), a[~f].mean()))
p = json.load(open(r"C:\holo\experiments\design_patterns_E.json"))
bits = set(x["bits"] for x in p)
known = set(s for m in ("B0", "B1", "B2", "B3") for s in o["designs"][m])
print(len(p), "patterns,", len(bits), "unique,", len(bits - known), "new")
print(subprocess.run(["powershell", "-NoProfile", "-Command",
      "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'fdtd_batch|fdtd-solutions|fdtd-engine' } | Select-Object ProcessId,Name,CreationDate | Format-Table -AutoSize | Out-String"],
      capture_output=True, text=True).stdout)
