"""Extract plain text from paper/SCID.docx and paper/SI.docx (zipfile + XML, no extra dependencies)."""
import zipfile, re, os
import xml.etree.ElementTree as ET
ROOT = r"c:\holo"
NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
os.makedirs(os.path.join(ROOT, "results", "paper_text"), exist_ok=True)
for name in ("SCID", "SI"):
    z = zipfile.ZipFile(os.path.join(ROOT, "paper", name + ".docx"))
    root = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(NS + "p"):
        t = "".join(x.text or "" for x in p.iter(NS + "t"))
        if t.strip(): paras.append(t)
    media = [n for n in z.namelist() if n.startswith("word/media/")]
    path = os.path.join(ROOT, "results", "paper_text", name + ".txt")
    open(path, "w", encoding="utf-8").write("\n".join(paras))
    print(name, "paragraphs", len(paras), "chars", sum(map(len, paras)), "images", len(media))
