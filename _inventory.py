import os
from pathlib import Path

root = Path(r"c:/holo")
rows = []
for fp in root.rglob("*"):
    if not fp.is_file():
        continue
    rp = str(fp.relative_to(root)).replace("\\", "/")
    if rp.startswith(".git/"):
        continue
    sz = fp.stat().st_size
    rows.append((sz, rp))

rows.sort(reverse=True)
total = sum(s for s, _ in rows)
print("TOTAL_FILES", len(rows), "TOTAL_BYTES", total, "({:.1f} MB)".format(total/1e6))
print("=== 30 LARGEST ===")
for s, rp in rows[:30]:
    print("{:>12}  {}".format(s, rp))
print()
# summary by top-level dir / ext
from collections import defaultdict
byext = defaultdict(lambda: [0, 0])
for s, rp in rows:
    ext = os.path.splitext(rp)[1].lower() or "(noext)"
    byext[ext][0] += 1
    byext[ext][1] += s
print("=== BY EXTENSION (count, MB) ===")
for ext, (c, b) in sorted(byext.items(), key=lambda x: -x[1][1]):
    print("{:>10}  {:>5} files  {:>9.2f} MB".format(ext, c, b/1e6))
print()
# top-level dirs
bydir = defaultdict(lambda: [0, 0])
for s, rp in rows:
    top = rp.split("/")[0] if "/" in rp else "(root)"
    bydir[top][0] += 1
    bydir[top][1] += s
print("=== BY TOP-LEVEL DIR (count, MB) ===")
for d, (c, b) in sorted(bydir.items(), key=lambda x: -x[1][1]):
    print("{:>18}  {:>5} files  {:>9.2f} MB".format(d, c, b/1e6))