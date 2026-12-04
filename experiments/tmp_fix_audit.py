import re
p = r"c:\holo\reports\manuscript_audit.md"
s = open(p, "r", encoding="utf-8").read()
n = 0

# Row A.18: replace the 1060/1064 sentence (tolerant to whitespace differences)
pat1 = re.compile(r"Wavelength\s+1060\s+vs\s+1064\s+nm\s+is\s+a\s+mismatch\s+between\s+the\s+two\s+files\s+\(SI\s+not\s+yet\s+checked\)\.")
new1 = ("The plan's \"1060 vs 1064 nm\" mismatch was NOT confirmed by a targeted text search: \"1064\" appears in neither "
        "extracted file, SI.txt mentions 1060 nm (and 1100, 1310, 1550 nm), and SCID.txt has no 1060/1064 value "
        "(it mentions 530, 670, 800 and 1550 nm). Embedded images were not OCR-checked. The oil index mismatch "
        "(1.44 main vs 1.51 SI) is verified.")
s, c = pat1.subn(new1, s)
n += c

pat2 = re.compile(r"The\s+1060\s+vs\s+1064\s+nm\s+mismatch\s+is\s+not\s+confirmed\s+by\s+the\s+first\s+text\s+search;\s+it\s+is\s+checked\s+separately\s+\(see\s+audit\.md\)\.")
new2 = ("The 1060 vs 1064 nm mismatch is not confirmed: a targeted search finds no \"1064\" in either extracted text "
        "(SI.txt mentions 1060 nm). Embedded images were not OCR-checked.")
s, c = pat2.subn(new2, s)
n += c

open(p, "w", encoding="utf-8").write(s)
print("replacements", n)
