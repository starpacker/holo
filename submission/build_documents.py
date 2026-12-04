"""Build manuscript, SI, cover letter (docx + pdf) and TOC graphic from saved artifacts.
Run: python submission\\build_documents.py
Results prose is read from reports/results_narrative.md (written by hand after the EM results exist;
'## ' lines are headings, blank lines separate paragraphs). If the file is missing, the build stops.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docgen_lib as dg  # noqa: E402
import static_sections as ss  # noqa: E402

ROOT = r"C:\holo"
SUB = os.path.join(ROOT, "submission")
FIG = os.path.join(ROOT, "figures")


def read(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def narrative(path):
    out = []
    for chunk in read(path).split("\n\n"):
        c = chunk.strip()
        if not c:
            continue
        if c.startswith("## "):
            out.append(("h2", c[3:].strip()))
        elif c.startswith("# "):
            out.append(("h1", c[2:].strip()))
        else:
            out.append(("p", " ".join(c.split())))
    return out


def figs(folder, names):
    out = []
    for n, cap in names:
        p = os.path.join(FIG, folder, n)
        if os.path.exists(p):
            out.append(("fig", p, cap, 6.0))
    return out


def manuscript_blocks():
    st = read(r"reports\status_label.txt").strip()
    b = [("title", "Self-consistent inverse design of multifunctional metasurfaces with an imperfect learned forward model"),
         ("p", "Authors and affiliations: [TO BE SUPPLIED BY THE AUTHORS]. Draft status: %s. This draft is for author review and has not been submitted." % st),
         ("h1", "Abstract"),
         ("p", read(r"reports\abstract.txt").strip()),
         ("h1", "Introduction"),
         ("p", read(r"reports\introduction.txt").strip())]
    b += ss.theory()
    b += ss.methods()
    b += [("h1", "Results and Discussion")]
    b += narrative(r"reports\results_narrative.md")
    b += ss.ablation_text()
    b += figs("main", [("Fig_phaseB_fdtd_rmse.png", "Independent FDTD-derived RMSE for B0-B3 on frozen targets."),
                       ("Fig_phaseE_device.png", "4x4 supercell: diffraction-order efficiencies from the FDTD run.")])
    b += [("h1", "Limitations"), ("p", read(r"reports\limitations.txt").strip()),
          ("h1", "Data and code availability"),
          ("p", "Scripts, frozen protocol, ledger and result artifacts are in the project directory (experiments/, results/, figures/). "
                "Repository URL and DOI: [TO BE SUPPLIED BY THE AUTHORS]."),
          ("h1", "References"), ("p", read(r"reports\reference_list.txt").strip())]
    return b


def si_blocks():
    b = [("title", "Supporting Information"),
         ("h1", "S1. Audit summary"), ("p", read(r"reports\si_audit_summary.txt").strip()),
         ("h1", "S2. Frozen protocol"), ("p", read(r"experiments\protocol.yaml").replace("\r", "")[:6000]),
         ("h1", "S3. Ablation figures")]
    b += figs("supporting", [("S_ablation_components.png", "Component ablation (surrogate-side)."),
                             ("S_ablation_search.png", "Discrete-search ablation (surrogate-side).")])
    b += [("h1", "S4. EM evaluation output")]
    for f in ("phaseB_eval_b2_designs.txt",):
        p = os.path.join(ROOT, "results", f)
        if os.path.exists(p):
            b.append(("p", open(p).read().replace("\n", " | ")))
    b += [("h1", "S5. Claim-to-evidence table")]
    rows = list(csv.reader(open(os.path.join(ROOT, "reports", "claim_evidence.csv"), encoding="utf-8")))
    b.append(("table", "Claims and their status.", rows[0], rows[1:]))
    b += [("h1", "S6. Environment"), ("p", read(r"reports\environment.md")[:3000])]
    return b


def cover_blocks():
    return [("title", "Cover letter (draft for author review)"),
            ("p", read(r"reports\cover_letter.txt").strip())]


def toc_graphic():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    txt = read(r"reports\toc_text.txt").strip().splitlines()
    fig, ax = plt.subplots(figsize=(3.25, 1.75), dpi=300)
    ax.axis("off")
    ax.text(0.5, 0.5, "\n".join(txt), ha="center", va="center", fontsize=7)
    fig.savefig(os.path.join(SUB, "TOC_Graphic.png"), dpi=300)
    plt.close(fig)
    from PIL import Image
    sys.path.append(r"c:\holo\.pydeps")
    Image.open(os.path.join(SUB, "TOC_Graphic.png")).convert("RGB").save(os.path.join(SUB, "TOC_Graphic.tif"), dpi=(300, 300))


if __name__ == "__main__":
    for name, blocks in (("manuscript", manuscript_blocks()), ("Supporting_Information", si_blocks()), ("cover_letter", cover_blocks())):
        dg.to_docx(blocks, os.path.join(SUB, name + ".docx"))
        dg.to_pdf(blocks, os.path.join(SUB, name + ".pdf"))
        print("built", name)
    toc_graphic()
    print("built TOC_Graphic")
