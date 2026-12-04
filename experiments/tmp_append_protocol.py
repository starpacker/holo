text = """
# ---- Amendment 1 (2026-12-02 21:05, before any FDTD result for B0-B3 exists) ----
geometry_mapping:
  rule: "6x6 bit k (row r=k//6, col c=k%6) -> rectangle 8*(r+1)+(c+1) of the 8x8 grid in fdtd/Double-sided.fsp (offset (1,1), as in dataset/st.txt); fdtd_batch.py --grid8"
  note: "earlier pilot runs (configs reduced_check, pilot_ref) used the 6x6 flat index, are discarded, but their EM hours are still charged"
postprocessing:
  rule_file: experiments/postproc_rule.json
  selection: "single rule = best pooled hypothesis (288-hypothesis grid, fixed in advance) on the 8 grid8 pilot rows; applied identically to B0-B3"
  caveat: "the stored dataset labels are NOT reproduced by the repository .fsp/template; FDTD-derived encoding is an independent physical metric, not a reproduction of dataset labels"
method_definitions:
  B0: "OtS network (train_back.py), cycle loss through ONE frozen forward net (ensemble member 0), hard threshold 0.5; seed 20261401, 4000 steps, batch 512"
  B1: "B0 + random single-bit-flip search, 180 evaluations, accept if f0 cycle MSE decreases; seeds 20261210+target index"
  B2: "same network/budget, ensemble-mean forward, VWCC (inverse ensemble-variance weights, stop-gradient, normalised), SHA (beta 1->20 over 80% of steps, straight-through hard last 20%)"
  B3: "B2 + UGR: 5 rounds of steepest descent over 36 single flips (180 evaluations), objective = ensemble RMSE + 1.0 * mean ensemble std"
  design_file: results/inverse/designs.json
  fdtd_patterns: experiments/design_patterns.json   # 96 unique geometries; first 48 entries = the 6+6 minimum
"""
open(r"C:\holo\experiments\protocol.yaml", "a", encoding="utf-8").write(text)
