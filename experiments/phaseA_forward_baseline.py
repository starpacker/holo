"""Phase A2: seeded forward-model baseline with a rotation-grouped split.

- Split: 180-degree rotation classes are kept together (no rotation leakage).
  80/10/10 train/val/test by class, seed 20261202.
- Model: the original StO architecture (train_for.py), Adam lr 1e-3, batch 64, MSE.
- Checkpoint selection on val RMSE only. Test RMSE is evaluated once at the end.
- Also evaluates the old checkpoints on the new test split. The old split cannot
  be reconstructed (unseeded shuffle), so those numbers may be contaminated.
  They are reported as such and are not a clean held-out result.

Usage: python phaseA_forward_baseline.py [epochs] [seed]
Outputs: results/forward_v0_seed<seed>/ (model, log, metrics.json, split.npz)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"C:\holo")
from train_for import StO  # noqa: F401  (also needed so old pickles resolve __main__.StO)

ROOT = r"C:\holo"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261202
SPLIT_SEED = 20261202
OUT = os.path.join(ROOT, "results", f"forward_v0_seed{SEED}")
os.makedirs(OUT, exist_ok=True)


def load():
    st = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
    X = np.array([[float(c) for c in s] for s in st], dtype=np.float32)
    Y = np.concatenate(
        [np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{w}.txt"), dtype=np.float32) for w in (530, 670, 800)],
        axis=1,
    )
    return st, X, Y


def grouped_split(st, seed):
    cls = {}
    for i, s in enumerate(st):
        cls.setdefault(min(s, s[::-1]), []).append(i)
    keys = sorted(cls)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(keys))
    n = len(keys)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    parts = [perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]]
    return [np.array(sorted(i for k in p for i in cls[keys[k]])) for p in parts]


def rmse_report(pred, Y):
    err = (pred - Y) ** 2
    out = {"rmse": float(np.sqrt(err.mean()))}
    for name, sl in (("530", slice(0, 20)), ("670", slice(20, 40)), ("800", slice(40, 60))):
        out["rmse_" + name] = float(np.sqrt(err[:, sl].mean()))
    return out


@torch.no_grad()
def predict(net, X, dev):
    net.eval()
    outs = []
    for i in range(0, len(X), 4096):
        outs.append(net(torch.from_numpy(X[i:i + 4096]).to(dev)).cpu().numpy())
    return np.concatenate(outs)


def main():
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st, X, Y = load()
    tr, va, te = grouped_split(st, SPLIT_SEED)
    np.savez(os.path.join(OUT, "split.npz"), train=tr, val=va, test=te)
    print(f"rows={len(st)} train={len(tr)} val={len(va)} test={len(te)} Y range=[{Y.min():.3f},{Y.max():.3f}]")
    # leakage check across the split
    rot = lambda s: s[::-1]
    trs = {min(st[i], rot(st[i])) for i in tr}
    leak = sum(min(st[i], rot(st[i])) in trs for i in te)
    print("rotation-class leakage test->train:", leak)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = StO().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    Xt, Yt = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(Y[tr]).to(dev)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    best = (1e9, -1)
    log = open(os.path.join(OUT, "train_log.txt"), "w")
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
        if ep % 5 == 0 or ep == EPOCHS - 1:
            v = rmse_report(predict(net, X[va], dev), Y[va])["rmse"]
            line = f"epoch {ep} val_rmse {v:.5f} elapsed_s {time.time() - t0:.0f}"
            print(line)
            log.write(line + "\n")
            log.flush()
            if v < best[0]:
                best = (v, ep)
                torch.save(net.state_dict(), os.path.join(OUT, "best_state.pt"))
    net.load_state_dict(torch.load(os.path.join(OUT, "best_state.pt")))
    res = {
        "seed": SEED,
        "split_seed": SPLIT_SEED,
        "epochs": EPOCHS,
        "best_epoch": best[1],
        "val": rmse_report(predict(net, X[va], dev), Y[va]),
        "test": rmse_report(predict(net, X[te], dev), Y[te]),
        "train": rmse_report(predict(net, X[tr], dev), Y[tr]),
        "gpu_hours": (time.time() - t0) / 3600,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "rotation_leakage_test_to_train": leak,
    }
    # baseline: predict the training mean
    mean = Y[tr].mean(0, keepdims=True)
    res["test_mean_predictor"] = rmse_report(np.repeat(mean, len(te), 0), Y[te])
    # old checkpoints on the new test split (possible contamination)
    old = {}
    for name in ("44033fe50l201.mdl", "forward_best_e50_l205.mdl", "forward_v2_best_e35_l193.mdl"):
        p = os.path.join(ROOT, "4", name)
        if os.path.exists(p):
            try:
                m = torch.load(p, map_location=dev, weights_only=False)
                old[name] = rmse_report(predict(m, X[te], dev), Y[te])
                old[name]["note"] = "old split unknown; test rows may have been in its training set"
            except Exception as e:  # report, do not hide
                old[name] = {"error": repr(e)}
    res["old_checkpoints_on_new_test"] = old
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
