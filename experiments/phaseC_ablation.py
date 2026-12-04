"""Phase C surrogate-side ablation (no EM). Independent evaluator = forward_v0 model (seed 20261202), which is NOT an ensemble
member and is not used in any training objective here. Evaluation sets: 300 test-split dataset responses (seed 20261501) and
300 random phase fields (seed 20261502). 3 training seeds per variant; same architecture, steps, batch, targets for all.
Variants (use_ens, vwcc, sha): A single-forward baseline, E ensemble-mean only, V +VWCC, S +SHA, VS +VWCC+SHA.
Search ablation (start from VS seed-0 designs, 180 evaluations): random flips on J_ugr, steepest RMSE-only (lambda 0), UGR (lambda 1).
Writes results/phaseC_ablation.json and .txt
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"C:\holo")
sys.path.insert(0, r"C:\holo\experiments")
import phaseB_inverse_methods as M  # noqa: E402

ROOT = r"C:\holo"
dev = M.dev
fe_net = M.load_fwd(os.path.join(ROOT, "results", "forward_v0_seed20261202", "best_state.pt"))
sp = np.load(os.path.join(ROOT, "results", "forward_v0_seed20261202", "split.npz"))
g1 = np.random.default_rng(20261501)
rows = g1.choice(sp["test"], 300, replace=False)
Yf = torch.from_numpy(M.Y[rows])
g2 = np.random.default_rng(20261502)
ph = torch.from_numpy(g2.uniform(-np.pi, np.pi, size=(300, 30)).astype(np.float32))
Yd = torch.stack([torch.sin(ph) / 2 + .5, torch.cos(ph) / 2 + .5], -1).reshape(300, 60)
sets = {"feasible": Yf.to(dev), "design": Yd.to(dev)}
out, lines = {}, []


def log(s):
    print(s, flush=True)
    lines.append(s)


@torch.no_grad()
def ev(b, y):
    e = (fe_net(b) - y) ** 2
    me, v = M.ens(b)
    return {"rmse_indep": float(e.mean(1).sqrt().mean()),
            "per_wl": [float(e[:, k * 20:(k + 1) * 20].mean(1).sqrt().mean()) for k in range(3)],
            "rmse_self_ens": float(((me - y) ** 2).mean(1).sqrt().mean())}


VAR = {"A": (False, False, False), "E": (True, False, False), "V": (True, True, False),
       "S": (True, False, True), "VS": (True, True, True)}
SEEDS = [20261401, 20261402, 20261403]
t0 = time.time()
nets0 = {}
for name, (ue, vw, sh) in VAR.items():
    for s in SEEDS:
        net = M.train(ue, vw, sh, seed=s)
        if s == SEEDS[0]:
            nets0[name] = net
        for kind, y in sets.items():
            b = M.design(net, y)
            r = ev(b, y)
            with torch.no_grad():
                soft = torch.sigmoid(M.logit(net, y))
                bin_ = float((2 * soft - 1).abs().mean())
                soft_err = float(((fe_net(soft) - y) ** 2).mean(1).sqrt().mean())
            r.update({"binariness": bin_, "soft_rmse_indep": soft_err})
            out.setdefault("%s_%s" % (name, kind), []).append(r)
        log("trained %s seed %d (%.0fs)" % (name, s, time.time() - t0))
log("")
for kind in sets:
    for name in VAR:
        rs = out["%s_%s" % (name, kind)]
        mu = lambda k: float(np.mean([r[k] for r in rs]))
        sd = float(np.std([r["rmse_indep"] for r in rs]))
        log("%s %-2s indep RMSE %.4f (sd over seeds %.4f) per-wl %s | self-ens %.4f | soft-input indep %.4f | binariness %.3f" %
            (kind, name, mu("rmse_indep"), sd, np.round(np.mean([r["per_wl"] for r in rs], 0), 4).tolist(),
             mu("rmse_self_ens"), mu("soft_rmse_indep"), mu("binariness")))
# search ablation
LAM = M.LAMBDA


def make_obj(lam):
    @torch.no_grad()
    def obj(b, y):
        m, v = M.ens(b)
        return ((m - y) ** 2).mean(1).sqrt() + lam * v.sqrt().mean(1)
    return obj


def rand_search(b0, y, obj, seed):
    g = torch.Generator().manual_seed(seed)
    b = b0.clone(); cur = obj(b, y)
    for _ in range(M.BUDGET):
        idx = torch.randint(36, (len(b),), generator=g).to(dev)
        c = b.clone(); r = torch.arange(len(b), device=dev)
        c[r, idx] = 1 - c[r, idx]
        j = obj(c, y); acc = j < cur
        b[acc] = c[acc]; cur = torch.where(acc, j, cur)
    return b


log("")
for kind, y in sets.items():
    b0 = M.design(nets0["VS"], y)
    res = {"start(VS)": ev(b0, y),
           "random_flips_Jugr": ev(rand_search(b0, y, make_obj(LAM), 20261601), y),
           "steepest_rmse_only": ev(M.ugr_search(b0, y, objective=make_obj(0.0)), y),
           "UGR_lambda1": ev(M.ugr_search(b0, y, objective=make_obj(LAM)), y)}
    out["search_" + kind] = res
    for k, r in res.items():
        log("search %s %-20s indep RMSE %.4f self-ens %.4f" % (kind, k, r["rmse_indep"], r["rmse_self_ens"]))
out["gpu_hours"] = (time.time() - t0) / 3600
log("gpu_hours %.3f" % out["gpu_hours"])
json.dump(out, open(os.path.join(ROOT, "results", "phaseC_ablation.json"), "w"), indent=1)
open(os.path.join(ROOT, "results", "phaseC_ablation.txt"), "w").write("\n".join(lines) + "\n")
