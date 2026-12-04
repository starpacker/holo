"""Write reports/environment.md: interpreter and dependency versions, a content hash of the code, and run commands.
git is not installed on this machine, so no commit hash can be recorded; a SHA-1 over the sorted
(relative path, file sha1) pairs of experiments/*.py, tests/*.py and the root *.py scripts is saved instead.
Run: python experiments\\record_environment.py
"""
import glob
import hashlib
import os
import sys
import time

ROOT = r"C:\holo"


def file_sha1(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def main():
    import numpy, scipy, matplotlib, torch
    files = sorted(glob.glob(os.path.join(ROOT, "experiments", "*.py")) +
                   glob.glob(os.path.join(ROOT, "tests", "*.py")) +
                   glob.glob(os.path.join(ROOT, "*.py")))
    pairs = [(os.path.relpath(f, ROOT), file_sha1(f)) for f in files]
    tree = hashlib.sha1("\n".join("%s %s" % p for p in pairs).encode()).hexdigest()
    out = ["# Environment record", "",
           "Generated: " + time.strftime("%Y-%m-%dT%H:%M:%S"),
           "",
           "- Python: " + sys.version.split()[0],
           "- numpy: " + numpy.__version__,
           "- scipy: " + scipy.__version__,
           "- matplotlib: " + matplotlib.__version__,
           "- torch: " + torch.__version__,
           "- Lumerical FDTD: version string is not recorded by the scripts; see reports/fsp_settings.md",
           "- git: not installed on this machine; no commit hash available.",
           "- Code content hash (sha1 over sorted path+sha1 pairs of %d .py files): `%s`" % (len(pairs), tree),
           "",
           "## Commands",
           "- Unit tests (no solver): `python -m unittest discover -s c:\\holo\\tests -v`",
           "- Record this file: `python experiments\\record_environment.py`",
           "- Figure regeneration: `python figures\\make_figures.py`",
           "- Manuscript/SI/cover letter rebuild: `python submission\\build_documents.py`",
           "",
           "## Per-file sha1",
           ""]
    out += ["- `%s` %s" % p for p in pairs]
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    open(os.path.join(ROOT, "reports", "environment.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("tree", tree, len(pairs))


if __name__ == "__main__":
    main()
