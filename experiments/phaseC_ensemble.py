"""Phase C1: forward ensemble (5 members, different init/batch-order seeds) on the frozen rotation-grouped split.

Members are trained on the train split only; checkpoint per member chosen on val RMSE; test evaluated once.
Reports single-member vs ensemble-mean test RMSE (unweighted, per wavelength) and the member spread.
Outputs: results/forward_ens/member<k>.pt, metrics.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"C:\holo")
from train_for import StO  # noqa: E402

ROOT = r"C:\holo"
OUT = os.path.join(ROOT, "results", "forward_ens")
os.makedirs(OUT, exist_ok=True)
EPOCHS = 60
SEEDS = [20261301, 20261302, 20261303, 20261304, 20261305]
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
X = np.array([[float(c) for c in s] for s in st], dtype=np.float32)
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])
sp = np.load(os.path.join(ROOT, "results", "forward_v0_seed20261202", "split.npz"))
tr, va, te = sp["train"], sp["val"], sp["test"]


@torch.no_grad()
def predict(net, Xa):
    net.eval()
    return np.concatenate([net(torch.from_numpy(Xa[i:i + 4096]).to(dev)).cpu().numpy() for i in range(0, len(Xa), 4096)])


def rep(p, y):
    e = (p - y) ** 2
    return {"rmse": float(np.sqrt(e.mean())), "530": float(np.sqrt(e[:, :20].mean())),
            "670": float(np.sqrt(e[:, 20:40].mean())), "800": float(np.sqrt(e[:, 40:].mean()))}


t0 = time.time()
preds_te, preds_va = [], []
for k, seed in enumerate(SEEDS):
    torch.manual_seed(seed)
    net = StO().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    Xt, Yt = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(Y[tr]).to(dev)
    g = torch.Generator().manual_seed(seed)
    best = (1e9, -1)
    path = os.path.join(OUT, f"member{k}.pt")
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(tr), generator=g).to(dev)
        for i in range(0, len(tr), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            loss = crit(net(Xt[idx]), Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 5 == 4:
            v = rep(predict(net, X[va]), Y[va])["rmse"]
            if v < best[0]:
                best = (v, ep)
                torch.save(net.state_dict(), path)
    net.load_state_dict(torch.load(path))
    preds_te.append(predict(net, X[te]))
    preds_va.append(predict(net, X[va]))
    print("member", k, "best_epoch", best[1], "val", round(best[0], 4), "test", round(rep(preds_te[-1], Y[te])["rmse"], 4),
          "elapsed_s", int(time.time() - t0), flush=True)

res = {"seeds": SEEDS, "epochs": EPOCHS,
       "members_test": [rep(p, Y[te]) for p in preds_te],
       "ensemble_test": rep(np.mean(preds_te, 0), Y[te]),
       "ensemble_val": rep(np.mean(preds_va, 0), Y[va]),
       "mean_member_spread_std": float(np.std(np.stack(preds_te), 0).mean()),
       "gpu_hours": (time.time() - t0) / 3600}
json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
print(json.dumps(res["ensemble_test"]), "single mean", np.mean([m["rmse"] for m in res["members_test"]]),
      "gpu_h", res["gpu_hours"])
