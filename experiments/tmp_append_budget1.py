text = """
## Ledger addendum (2026-12-02 21:25, GPU and EM measured so far)
| Item | EM job-hours | GPU-hours |
|---|---|---|
| Forward baseline f0 (rotation-grouped split, 150 epochs) | 0 | 0.035 |
| Forward ensemble, 5 members | 0 | 0.073 |
| B0/B2 inverse networks (results/inverse/designs.json) | 0 | 0.023 |
| Phase C ablation (A, E, V, S, VS x 3 seeds, search ablation) | 0 | 0.217 |
| Pilot FDTD, wrong geometry mapping (reduced_check, pilot_ref; discarded but charged) | 0.40 | 0 |
| Pilot FDTD, correct 8x8 mapping (grid8_check, pilot_grid8; 8 rows) | about 0.6 | 0 |
| Cumulative so far | about 1.3 (including the 0.17 h estimate for run0) | about 0.35 |

The per-job EM ledger (results/fdtd_ledger.csv) is the authoritative record. Measured cost of the reduced template with the correct mapping is 0.066 to 0.105 h per pattern (mean about 0.08 h), so 96 designs cost about 7.7 h.
"""
open(r"C:\holo\reports\budget.md", "a", encoding="utf-8").write(text)
print("ok")
