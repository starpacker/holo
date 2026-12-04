"""Phase E device design: 16 cells of a 4x4 supercell (D = 1.92 um), 4 channels, B0 / B1 / B3 pipelines with masked targets.

Construction rule (fixed before any device FDTD run; also written to reports/phaseE_design_rule.md):
  cell (i, j), i along x, j along y, cell index 4*i + j.
  Channel phase targets (phase gradient 2*pi per 4 cells -> first diffraction order, D = 1.92 um):
    670 nm, pol 0 deg  (xx): phi = +2*pi*i/4    desired order (+1, 0)
    670 nm, pol 90 deg (yy): phi = -2*pi*i/4    desired order (-1, 0)
    800 nm, pol 0 deg  (xx): phi = +2*pi*j/4    desired order (0, +1)
    800 nm, pol 90 deg (yy): phi = -2*pi*j/4    desired order (0, -1)
  Only these 4 phases (8 of 60 vector entries) are constrained; the other 26 phases are masked out.
  Target encoding: [sin(phi)/2+.5, cos(phi)/2+.5] at index wl_idx*20 + pol_idx*2 (+0 / +1); wl_idx 1 = 670, 2 = 800; pol_idx 0 = 0 deg, 5 = 90 deg.
  Pipelines (same code and budgets as phaseB_inverse_methods.py, masked loss):
    B0: OtS network, one frozen forward net f0, plain masked MSE, threshold at 0.5.
    B1: B0 + 180 random single-bit flips accepted if masked f0 MSE decreases (equal evaluation budget).
    B3: ensemble + VWCC + SHA network, then 5 steepest-descent rounds on masked ensemble RMSE + 1.0 * masked mean ensemble std.
  Network input = target with unconstrained entries set to 0.5 (neutral). Training: random masks of 2..8 phases, targets as in phaseB.
  Phase-sign convention of the stored encoding versus the solver is NOT verified here; phaseE_supercell.py analyse reports the
  mirrored orders too so a convention flip is visible rather than hidden.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\holo\experiments")
import phaseB_inverse_methods as P  # noqa: E402

dev = P.dev
CH = [(1, 0), (1, 5), (2, 0), (2, 5)]
ENT = sorted(e for w, p in CH for e in (w * 20 + p * 2, w * 20 + p * 2 + 1))
OUT = r"C:\holo\results\phaseE_devices"
os.makedirs(OUT, exist_ok=True)


def device_targets():
    y = torch.full((16, 60), 0.5)
    m = torch.zeros(16, 60)
    m[:, ENT] = 1
    for ci in range(16):
        i, j = divmod(ci, 4)
        for (w, p), ph in zip(CH, [2 * np.pi * i / 4, -2 * np.pi * i / 4, 2 * np.pi * j / 4, -2 * np.pi * j / 4]):
            y[ci, w * 20 + p * 2] = float(np.sin(ph)) / 2 + .5
            y[ci, w * 20 + p * 2 + 1] = float(np.cos(ph)) / 2 + .5
    return y.to(dev), m.to(dev)


def msum(x, m):
    return (x * m).sum(1) / m.sum(1)


def train_masked(use_ens, vwcc, sha, seed=P.SEED_TRAIN, steps=P.STEPS):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = P.OtS().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for s in range(steps):
        net.train()
        y = P.sample_targets(g, P.BATCH)
        k = torch.from_numpy(g.integers(2, 9, size=P.BATCH)).to(dev)
        rank = torch.rand(P.BATCH, 30, device=dev).argsort(1).argsort(1)
        m = (rank < k[:, None]).float().repeat_interleave(2, 1)
        z = P.logit(net, y * m + 0.5 * (1 - m))
        if sha:
            beta = 1 + 19 * min(1.0, s / (0.8 * steps))
            x = torch.sigmoid(beta * z)
            if s >= 0.8 * steps:
                x = x + ((x > .5).float() - x).detach()
        else:
            x = torch.sigmoid(z)
        if use_ens:
            mu, v = P.ens(x)
            if vwcc:
                w = 1.0 / (v.detach() + 1e-4)
                w = w / w.mean(1, keepdim=True)
                loss = (msum(w * (mu - y) ** 2, m)).mean()
            else:
                loss = msum((mu - y) ** 2, m).mean()
        else:
            loss = msum((P.f0(x) - y) ** 2, m).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


def j_single(b, yy):
    y, m = yy[:, :60], yy[:, 60:]
    with torch.no_grad():
        return msum((P.f0(b) - y) ** 2, m)


def j_ugr(b, yy):
    y, m = yy[:, :60], yy[:, 60:]
    with torch.no_grad():
        mu, v = P.ens(b)
        return msum((mu - y) ** 2, m).sqrt() + P.LAMBDA * msum(v.sqrt(), m)


def main():
    y, m = device_targets()
    yy = torch.cat([y, m], 1)
    xin = y * m + 0.5 * (1 - m)
    net0 = train_masked(False, False, False)
    net2 = train_masked(True, True, True)
    B = {"B0": P.design(net0, xin)}
    P.J_single = j_single  # random_flip_search looks J_single up in the module namespace
    B["B1"] = P.random_flip_search(B["B0"], yy, [P.SEARCH_SEED + 100 + i for i in range(16)])
    B["B2"] = P.design(net2, xin)
    B["B3"] = P.ugr_search(B["B2"], yy, objective=j_ugr)
    summ = {}
    for k, b in B.items():
        cells = ["".join(str(int(v)) for v in row) for row in b.cpu().numpy()]
        json.dump({"cells": cells}, open(os.path.join(OUT, "DEVICE_%s.json" % k), "w"))
        with torch.no_grad():
            mu, v = P.ens(b)
            e_ens = msum((mu - y) ** 2, m).sqrt().mean().item()
            e_f0 = msum((P.f0(b) - y) ** 2, m).sqrt().mean().item()
        summ[k] = {"masked_ens_rmse": e_ens, "masked_f0_rmse": e_f0, "unique_cells": len(set(cells)),
                   "mean_fill": float(np.mean([c.count("1") for c in cells]) / 36)}
        print(k, summ[k])
    json.dump(summ, open(os.path.join(OUT, "surrogate_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
