import json
p = json.load(open(r"c:\holo\experiments\design_patterns.json", encoding="utf-8"))
json.dump(p[:48], open(r"c:\holo\experiments\design_patterns_s1.json", "w"))
json.dump(p[48:], open(r"c:\holo\experiments\design_patterns_s2.json", "w"))
print(len(p), p[0]["id"], p[47]["id"], p[48]["id"])
