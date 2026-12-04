"""Extract the reference list from paper/SCID.docx (text only, no network). Writes reports/refs_extracted.txt."""
import re
import zipfile

p = r"C:\holo\paper\SCID.docx"
x = zipfile.ZipFile(p).read("word/document.xml").decode("utf8")
paras = re.findall(r"<w:p[ >].*?</w:p>", x, flags=re.S)
txt = []
for q in paras:
    t = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", q, flags=re.S))
    if t.strip():
        txt.append(t.strip())
start = 0
for i, t in enumerate(txt):
    if t.lower().startswith("references"):
        start = i
refs = txt[start:]
open(r"C:\holo\reports\refs_extracted.txt", "w", encoding="utf-8").write("\n".join(refs))
print("paragraphs", len(txt), "ref start", start, "ref lines", len(refs))
