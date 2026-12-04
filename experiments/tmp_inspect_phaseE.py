import os, glob, time
R = r"C:\holo\results\phaseE"
for n in ("B3", "B0", "B1"):
    d = os.path.join(R, n)
    print("==", n)
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        print("  %-12s %12d  %s" % (f, os.path.getsize(p), time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))))
    lg = os.path.join(d, "dev_p0.log")
    L = open(lg, errors="ignore").read().splitlines()
    print("  log lines", len(L))
    for l in L[-2:]:
        print("  >", l[:200])
    print("  'Simulation completed' lines:", [l[:120] for l in L if "complet" in l.lower() and "% complete" not in l][:5])
    print("  starts:", [l[:100] for l in L if "total iterations" in l or "Starting" in l])
try:
    import h5py
    print("h5py", h5py.__version__)
    with h5py.File(os.path.join(R, "B3", "pol0.mat"), "r") as f:
        for k in f.keys():
            print(k, f[k].shape, f[k].dtype)
except Exception as e:
    print("h5py problem:", repr(e))
