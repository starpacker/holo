"""Single FDTD -> dataset-encoding rule used for every method (rule is chosen once, from the pilot, before B2 runs).
rule = dict(off, g, layout, conj, pol, order, neg) with the same meaning as in phaseB_pilot_compare.py.
Returns the 60-vector (wavelength-major, polarization angle, (sin, cos)) and the 30 phases and 30 transmitted amplitudes."""
import csv
import json
import os
import numpy as np

ROOT = r"C:\holo"
LAYOUTS = {
    "T=[[0,2],[3,1]]": lambda r: np.array([[r[0], r[2]], [r[3], r[1]]]),
    "T=[[0,3],[2,1]]": lambda r: np.array([[r[0], r[3]], [r[2], r[1]]]),
    "T=[[0,1],[2,3]]": lambda r: np.array([[r[0], r[1]], [r[2], r[3]]]),
}


def load_key(key):
    lines = open(os.path.join(ROOT, "results", "fdtd_cache", key, "single_data.txt")).read().splitlines()
    return np.array([[complex(x.replace("i", "j")) for x in l.split()] for l in lines if len(l.split()) == 16])


def ledger(cfg):
    out = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "fdtd_ledger.csv"))):
        if r["config_name"] == cfg and r["ok"] == "True":
            out[r["id"]] = r["key"]
    return out


def encode(d, rule):
    ph, amp = [], []
    for wl in (530, 670, 800):
        cols = list(range(rule["g"] * 4, rule["g"] * 4 + 4))
        T = LAYOUTS[rule["layout"]](d[wl // 10 - 52 + rule["off"]][cols])
        T = np.conj(T) if rule["conj"] else T
        for i in range(10):
            th = i / 10 * np.pi
            A = np.array([np.cos(th), np.sin(th)])
            B = A if rule["pol"] == "AtA" else np.array([-np.sin(th), np.cos(th)])
            v = B @ T @ A
            ph.append(np.angle(v) * (-1 if rule["neg"] else 1)); amp.append(abs(v))
    ph = np.array(ph)
    a, b = (np.sin(ph), np.cos(ph)) if rule["order"] == "sc" else (np.cos(ph), np.sin(ph))
    return np.stack([a / 2 + .5, b / 2 + .5], -1).reshape(60), ph, np.array(amp)


def load_rule():
    return json.load(open(os.path.join(ROOT, "experiments", "postproc_rule.json")))
