# SCID project: final report

Status label: PARTIAL - simplified pipeline supported on design targets; full method with uncertainty guidance not supported

## Summary

- The full method B3 (SCID with uncertainty-guided refinement and the UGR objective) does not improve the independent FDTD metric over the conventional network B0 or the equal-budget random-flip control B1. On design targets its differences from B0 and B1 include zero; on feasible targets it is significantly worse than B1. See reports/results_narrative.md.
- A simplified pipeline does show a supported improvement. B5 (ensemble forward network plus SHA, binarised, then a steepest-descent search with an RMSE-only objective) beats B0 on design targets (mean difference -0.0208, 95% CI -0.0368 to -0.0050, 9 wins, 3 losses), beats B3 (-0.0192) and beats B4 (-0.0203, 11 wins, 1 loss). The component that carries the gain is the discrete search, not the uncertainty term.
- The uncertainty-guided weight (VWCC) and the UGR objective do not contribute to the gain, in either the FDTD study or the surrogate ablation.
- Effects are small relative to the absolute error level (0.41 to 0.51), and the FDTD project does not reproduce the dataset labels, so the error floor is dominated by solver/dataset mismatch.

## Completed phases

- Phase A (audit): done. The repository FDTD project does not reproduce the stored dataset labels (pooled MAE 0.3385 against 0.3634 for a null predictor on 8 pilot rows). See reports/audit.md.
- Phase B (independent FDTD comparison, 12 feasible and 12 design targets per method): done for B0, B1, B2, B3. Sources: results/phaseB_eval_b2_designs.txt and results/post_final.log; manifest results/manifest.csv (612 rows).
- Phase C (surrogate-side ablation, 3 seeds): done. The ensemble helps. VWCC and UGR do not beat random flips or RMSE-only search. Source: results/phaseC_ablation.txt.
- Phase D (theory note): done. The claim of an irreducible lower bound was removed. Source: reports/theory_note.md.
- Phase E (device demonstration): done, three devices (B0, B1, B3), all four channels evaluated. See below and reports/results_phaseE.md.
- Phase E2 / B4-B5 (simplified pipeline): done. B5 improves on B0, B3 and B4 on design targets. Source: results/post_final.log (experiments/phaseE2_evaluate.py).
- Phase F (holography provenance): done. Earlier holography results are LPA-based, not full-wave. See reports/phaseF_provenance.md.

## Independent FDTD comparison (key numbers)

Mean FDTD RMSE, 12 feasible / 12 design targets: B0 0.4428/0.5074, B1 0.4141/0.5009, B2 0.4310/0.4962, B3 0.4368/0.5058, B4 0.4400/0.5069, B5 0.4399/0.4866.

Supported differences (95% paired bootstrap, n = 12): on design targets, B5 minus B0 -0.0208 (-0.0368 to -0.0050), B5 minus B4 -0.0203 (-0.0332 to -0.0085), B5 minus B3 -0.0192 (-0.0325 to -0.0061). On feasible targets, B1 minus B0 -0.0287 (-0.0443 to -0.0134) and B3 minus B1 0.0227 (0.0018 to 0.0458, i.e. B1 better). All other comparisons include zero.

## Phase E (device demonstration), complete

Each device is a 4x4 periodic supercell (period 1.92 um) simulated in the repository FDTD project; 104,900 iterations and about 4 h per polarisation. All four channels were evaluated for each of B0, B1 and B3. Device B2 was not run because a further run would have exceeded the 24 EM-hour budget (see reports/budget.md).

| Device | 670 nm xx -> (+1,0) | 670 nm yy -> (-1,0) | 800 nm xx -> (0,+1) | 800 nm yy -> (0,-1) | Passed |
|---|---|---|---|---|---|
| B0 | 1.21% (zero order stronger): fail | 2.11%: pass | 1.28% (marginal): pass | 0.71% ((-1,0) stronger): fail | 2/4 |
| B1 | 2.76%: pass | 4.14%: pass | 3.22%: pass | 2.61%: pass | 4/4 |
| B3 | 3.36%: pass | 5.34%: pass | 1.71% ((-1,0) 2.24% stronger): fail | 3.68%: pass | 3/4 |
| B2 | not run (budget) | not run | not run | not run | n/a |

A channel passes when the desired order is at least 1% and is the strongest co-polarised order. The conventional network B0 passes two channels, the full method B3 passes three, and the random-flip control B1 passes all four. B3 has the highest single-channel efficiency (5.34% at 670 nm yy). Because there is one device per method and no repeated designs, the demonstration supports only that B3 and B1 both steer three or four channels and clearly beat B0; it does not by itself show a benefit of uncertainty-guided refinement. Details: reports/results_phaseE.md. Claim-by-claim assessment and options: reports/claim_support_assessment.md.

## Budget

Cumulative EM hours are 23.62 of the 24 hour cap; the remaining supercell work (B2 and any repeats) would exceed it, so it needs a further budget decision. See reports/budget.md. No further FDTD work was run.

## Code and data packaging

- Framework description: reports/framework.md
- Claim-to-evidence map: reports/claim_evidence.csv
- File manifest: results/manifest.csv (612 rows, includes B4 and B5 designs)
- Unit tests: tests/test_encode_and_cache.py (9 tests, all pass)
- Environment record: reports/environment.md
- Phase E analysis fix: experiments/phaseE_supercell.py reads MATLAB v7.3 files with h5py and evaluates every saved polarisation (x and y).
- Consolidated results: results/post_final.log combines stages 1 and 2 into the 612-row manifest and recomputes the paired bootstrap intervals at n = 12.