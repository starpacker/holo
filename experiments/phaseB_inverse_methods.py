"""Phase B2: inverse-design methods B0-B3 on the frozen targets (surrogate side only; EM validation is a separate step).

Definitions implemented here (written down before any comparative result exists):
  B0  OtS network (train_back.py architecture), loss = MSE(f0(sigmoid(z)), y) through ONE frozen forward net (member 0
      of the ensemble), binarised at 0.5 after training. No search.
  B1  B0 design + random single-bit-flip search, 180 candidate evaluations, accept if the f0 cycle MSE decreases.
  B2  SCID without UGR: same network/budget as B0, forward = 5-member ensemble mean,
      VWCC  = cycle loss with per-sample, per-output weights w ~ 1/(ensemble variance + eps), normalised to mean 1,
              computed under stop-gradient;
      SHA   = soft-to-hard annealing: x = sigmoid(beta*z), beta 1 -> 20 over the first 80% of steps, then a
              straight-through hard threshold for the last 20%.
  B3  B2 design + UGR: 5 rounds of steepest descent over all 36 single flips (5*36 = 180 evaluations) on the objective
      J = RMSE(ensemble mean, y) + LAMBDA * mean ensemble std (LAMBDA = 1.0, fixed a priori).
Training targets: 50% dataset responses of TRAIN-split rows, 50% random phase fields; no test/target information used.
Outputs: results/inverse/designs.json, metrics.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\holo")
from train_back import StO, OtS  # noqa: E402

ROOT = r"C:\holo"
OUT = os.path.join(ROOT, "results", "inverse")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
STEPS, BATCH, LAMBDA, BUDGET = 4000, 512, 1.0, 180
SEED_TRAIN = 20261401
SEARCH_SEED = 20261210

st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
X = np.array([[float(c) for c in s] for s in st], dtype=np.float32)
Y = np.hstack([np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)])
sp = np.load(os.path.join(ROOT, "results", "forward_v0_seed20261202", "split.npz"))
tr = sp["train"]
tg = np.load(os.path.join(ROOT, "experiments", "targets_frozen.npz"))
feas_rows = tg["feasible_rows"]
T = np.concatenate([Y[feas_rows], tg["design_target"].astype(np.float32)])  # 24 x 60
kind = ["feasible"] * len(feas_rows) + ["design"] * len(tg["design_target"])


def load_fwd(path):
    n = StO().to(dev)
    n.load_state_dict(torch.load(path, map_location=dev))
    n.eval()
    for p in n.parameters():
        p.requires_grad_(False)
    return n


members = [load_fwd(os.path.join(ROOT, "results", "forward_ens", f"member{k}.pt")) for k in range(5)]
f0 = members[0]


def ens(x):
    p = torch.stack([m(x) for m in members])  # 5,B,60
    return p.mean(0), p.var(0, unbiased=False)


def logit(net, x):
    x = F.relu(net.fc1(x)); x = F.relu(net.fc2(x)); x = F.relu(net.fc3(x)); x = F.relu(net.fc4(x))
    x = x.view(-1, 16, 6, 6)
    x = F.relu(net.bn1(net.conv1(x)))
    return net.bn2(net.conv2(x)).view(-1, 36)


def sample_targets(g, n):
    k = n // 2
    idx = torch.from_numpy(tr[g.integers(len(tr), size=k)])
    a = torch.from_numpy(Y[idx.numpy()])
    ph = torch.from_numpy(g.uniform(-np.pi, np.pi, size=(n - k, 30)).astype(np.float32))
    b = torch.stack([torch.sin(ph) / 2 + .5, torch.cos(ph) / 2 + .5], -1).reshape(n - k, 60)
    return torch.cat([a, b]).to(dev)


def train(use_ens, vwcc, sha, seed=SEED_TRAIN, steps=STEPS):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = OtS().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for s in range(steps):
        net.train()
        y = sample_targets(g, BATCH)
        z = logit(net, y)
        if sha:
            beta = 1 + 19 * min(1.0, s / (0.8 * steps))
            x = torch.sigmoid(beta * z)
            if s >= 0.8 * steps:
                x = x + ((x > .5).float() - x).detach()
        else:
            x = torch.sigmoid(z)
        if use_ens:
            m, v = ens(x)
            if vwcc:
                w = 1.0 / (v.detach() + 1e-4)
                w = w / w.mean(1, keepdim=True)
                loss = (w * (m - y) ** 2).mean()
            else:
                loss = ((m - y) ** 2).mean()
        else:
            loss = ((f0(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


@torch.no_grad()
def design(net, y):
    return (logit(net, y) > 0).float()


@torch.no_grad()
def J_single(b, y):
    return ((f0(b) - y) ** 2).mean(1)


@torch.no_grad()
def J_ugr(b, y):
    m, v = ens(b)
    return ((m - y) ** 2).mean(1).sqrt() + LAMBDA * v.sqrt().mean(1)


def random_flip_search(b0, y, seeds):
    b = b0.clone(); cur = J_single(b, y)
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    for _ in range(BUDGET):
        idx = torch.tensor([int(torch.randint(36, (1,), generator=gg)) for gg in gens], device=dev)
        c = b.clone(); r = torch.arange(len(b), device=dev)
        c[r, idx] = 1 - c[r, idx]
        j = J_single(c, y); acc = j < cur
        b[acc] = c[acc]; cur = torch.where(acc, j, cur)
    return b


def ugr_search(b0, y, rounds=BUDGET // 36, objective=J_ugr):
    b = b0.clone(); n = len(b)
    cur = objective(b, y)
    eye = torch.eye(36, device=dev)
    for _ in range(rounds):
        cand = (b[:, None, :] + eye[None]) % 2  # n,36,36: candidate j flips bit j (XOR e_j)
        j = objective(cand.reshape(-1, 36), y.repeat_interleave(36, 0)).view(n, 36)
        jb, ib = j.min(1)
        acc = jb < cur
        sel = cand[torch.arange(n), ib]
        b[acc] = sel[acc]; cur = torch.where(acc, jb, cur)
    return b


@torch.no_grad()
def surrogate_metrics(b, y):
    m, v = ens(b)
    return {"cycle_rmse_ens": ((m - y) ** 2).mean(1).sqrt().cpu().tolist(),
            "cycle_rmse_f0": ((f0(b) - y) ** 2).mean(1).sqrt().cpu().tolist(),
            "ens_std": v.sqrt().mean(1).cpu().tolist()}


if __name__ == "__main__":
    t0 = time.time()
    y = torch.from_numpy(T).to(dev)
    net0 = train(False, False, False)
    net2 = train(True, True, True)
    print("trained B0,B2 in %.0fs" % (time.time() - t0), flush=True)
    B = {"B0": design(net0, y)}
    B["B1"] = random_flip_search(B["B0"], y, [SEARCH_SEED + i for i in range(len(T))])
    B["B2"] = design(net2, y)
    B["B3"] = ugr_search(B["B2"], y)
    res = {"kind": kind, "feasible_rows": feas_rows.tolist(), "designs": {}, "surrogate": {}}
    for k, b in B.items():
        res["designs"][k] = ["".join(str(int(v)) for v in row) for row in b.cpu().numpy()]
        res["surrogate"][k] = surrogate_metrics(b, y)
    res["gpu_hours"] = (time.time() - t0) / 3600
    json.dump(res, open(os.path.join(OUT, "designs.json"), "w"), indent=1)
    for k in B:
        a = np.array(res["surrogate"][k]["cycle_rmse_ens"]); f = np.array([kk == "feasible" for kk in kind])
        print(k, "ens-cycle RMSE feasible %.4f design %.4f | f0-cycle %.4f" %
              (a[f].mean(), a[~f].mean(), np.mean(res["surrogate"][k]["cycle_rmse_f0"])))
    print("unique designs:", len(set(s for k in B for s in res["designs"][k])))
