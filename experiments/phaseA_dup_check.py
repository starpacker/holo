"""Phase A1.4: duplicate / 180-degree rotation / NaN check on dataset/st_36.txt and opr_*.txt."""
import numpy as np, collections, os
ROOT = r"c:\holo"
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

lines = [l.strip() for l in open(os.path.join(ROOT, "dataset", "st_36.txt")) if l.strip()]
P("n_rows", len(lines), "unique strings", len(set(lines)))
X = np.array([[int(c) for c in l] for l in lines], dtype=np.int8).reshape(-1, 6, 6)
P("bad_len", sum(len(l) != 36 for l in lines))
P("fill fraction mean", float(X.mean()), "min", int(X.sum((1, 2)).min()), "max", int(X.sum((1, 2)).max()))

def key(a): return a.tobytes()
rot = X[:, ::-1, ::-1]
keys = [key(a) for a in X]
rkeys = [key(a) for a in rot]
cnt = collections.Counter(keys)
P("exact duplicate groups (count>1):", sum(1 for v in cnt.values() if v > 1),
  "rows involved:", sum(v for v in cnt.values() if v > 1))
canon = [min(k, r) for k, r in zip(keys, rkeys)]
cc = collections.Counter(canon)
P("unique classes under 180deg rotation:", len(cc))
P("classes with >1 member:", sum(1 for v in cc.values() if v > 1),
  "rows involved:", sum(v for v in cc.values() if v > 1))
selfsym = sum(1 for k, r in zip(keys, rkeys) if k == r)
P("self-symmetric (rot180 == itself) rows:", selfsym)
pairs_distinct = sum(1 for k, r in zip(keys, rkeys) if k != r and r in cnt)
P("rows whose distinct 180deg partner is also in dataset:", pairs_distinct)

# are responses for duplicates / rotated partners consistent?
R = {}
for wl in (530, 670, 800):
    R[wl] = np.loadtxt(os.path.join(ROOT, "dataset", f"opr_{wl}.txt"))
    P("opr", wl, R[wl].shape, "NaN", int(np.isnan(R[wl]).sum()), "inf", int(np.isinf(R[wl]).sum()))
Y = np.concatenate([R[w] for w in (530, 670, 800)], axis=1)
idx = collections.defaultdict(list)
for i, c in enumerate(canon): idx[c].append(i)
d_exact, d_rot = [], []
for c, ids in idx.items():
    if len(ids) < 2: continue
    for j in ids[1:]:
        e = float(np.abs(Y[ids[0]] - Y[j]).mean())
        (d_exact if keys[ids[0]] == keys[j] else d_rot).append(e)
for name, d in (("exact-duplicate", d_exact), ("rot180-partner", d_rot)):
    if d: P(name, "pairs", len(d), "MAE mean %.4f median %.4f max %.4f" % (np.mean(d), np.median(d), np.max(d)))
    else: P(name, "pairs 0")
# baseline MAE between random distinct rows
rng = np.random.RandomState(0)
a = rng.randint(0, len(Y), 5000); b = rng.randint(0, len(Y), 5000)
P("random-pair MAE (seed 0): %.4f" % float(np.abs(Y[a] - Y[b]).mean()))
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
open(os.path.join(ROOT, "results", "phaseA_dup_check.txt"), "w").write("\n".join(out) + "\n")
