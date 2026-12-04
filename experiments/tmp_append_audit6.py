audit = """
18. Correct-mapping pilot (VERIFIED, `results/phaseB_grid8_pilot.txt`, `results/phaseB_discrepancy.txt`, config `pilot_grid8`, 8 dataset rows: 0, 8632, 16536, 18999, 23589, 24211, 33832, 35660, 0.60 EM h). Best of 288 pre-specified conversions, pooled MAE 0.3385 (null, random dataset row vs pilot row: mean 0.3634, 5th percentile 0.1837; median over hypotheses 0.4086). That hypothesis is frozen as `experiments/postproc_rule.json` before any B0-B3 FDTD result. The stored labels are NOT reproduced by the repository .fsp and template. RMSE on the 60-vector (mean over the 8 rows): FDTD vs stored label 0.4339 (null with random labels 0.4352); surrogate f0 vs FDTD 0.3897 (null, f0 of another row 0.4067); ensemble vs FDTD 0.3874; f0 vs stored label 0.1806.
    Consequence: the existing weights predict the repository FDTD response only about 5% better than chance. The as-is B0-B3 test is therefore likely to show no physical benefit, and a null result there says little about SCID itself.
    Decision (made before the B2 batch, protocol Amendment 2): run the 48-design 6+6 minimum first with the existing weights (a legitimate pre-declared test of whether dataset-trained surrogates transfer to this FDTD), evaluate it once, and report the result as measured. Calibration on FDTD-labelled patterns is considered only afterwards and only if EM budget remains, and would be reported as a separate, post-hoc stage.
"""
proto = """
# ---- Amendment 2 (2026-12-02 21:30, before the B2 FDTD batch is launched) ----
postprocessing_frozen:
  rule: experiments/postproc_rule.json
  pooled_mae_on_8_pilot_rows: 0.3385
  null_mean_mae: 0.3634
  discrepancy_rmse: {fdtd_vs_label: 0.4339, f0_vs_fdtd: 0.3897, ensemble_vs_fdtd: 0.3874, f0_vs_label: 0.1806}
contingency:
  stage1: "run the first 48 entries of design_patterns.json (6 feasible + 6 design targets x B0-B3) with existing weights, config b2_designs, reduced template, --grid8; evaluate once with phaseB_evaluate.py b2_designs 6"
  stage2: "remaining 48 entries only if stage 1 completes and budget allows; cut rule applies"
  stage3: "FDTD-labelled calibration/fine-tune only if budget remains after stage 1 and the device demo; reported as post-hoc"
"""
open(r"c:\holo\reports\audit.md", "a", encoding="utf-8").write(audit)
open(r"c:\holo\experiments\protocol.yaml", "a", encoding="utf-8").write(proto)
print("ok")
