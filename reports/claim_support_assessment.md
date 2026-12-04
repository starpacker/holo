# Do the new experiments support the paper's conclusions?

Short answer: not as written. The full method with uncertainty guidance is not supported, but a simplified pipeline (B5) does give a statistically supported gain on design targets, and both the full method and the control beat the conventional network in the supercell demonstration. The new FDTD evidence supports a narrower paper than the original manuscript. Sources: results/post_final.log, results/phaseC_ablation.txt, results/phaseE/*/efficiency.txt, reports/claim_evidence.csv.

## Claim by claim

| Original claim | Evidence | Verdict |
|---|---|---|
| The full method (SCID with UGR, B3) lowers the independent FDTD error against the conventional inverse network | B3 minus B0: feasible -0.0060 (CI -0.0245 to 0.0150, n=12); design -0.0016 (CI -0.0202 to 0.0149, n=12). B3 minus B1 (equal-budget random flips): feasible +0.0227 (CI 0.0018 to 0.0458, B1 better), design +0.0049 (CI -0.0079 to 0.0156). | Not supported. B3 is never significantly better than B0 or B1, and is significantly worse than B1 on feasible targets. |
| UGR (uncertainty-guided refinement) adds value over random flips or RMSE-only search | Surrogate-side ablation: random flips 0.1856 / 0.4402, RMSE-only steepest 0.1828 / 0.4378, UGR 0.1848 / 0.4471 (feasible / design). FDTD: B5 (RMSE-only search) beats B3 (UGR) on design targets, -0.0192 (CI -0.0325 to -0.0061). | Not supported. UGR is at best equal; an RMSE-only search objective does better. |
| VWCC (error-weighted cycle consistency) helps | Ablation: V 0.2268 / 0.4144 against E 0.2124 / 0.4113; VS 0.2296 / 0.4447 against S 0.2076 / 0.4079. | Not supported. |
| SHA helps | S 0.2076 / 0.4079 against E 0.2124 / 0.4113. | Weak. Differences are well inside seed noise (3 seeds). |
| SCID without UGR (B2) beats the conventional network | FDTD B2 minus B0: feasible -0.0118 (CI -0.0289 to 0.0078, 9W 3L); design -0.0111 (CI -0.0272 to 0.0050, 9W 3L), n=12. | Not significant. On 12 targets the B2 gain no longer excludes zero (the earlier 6-target stage-1 gain did not replicate at n=12). |
| An ensemble forward network improves the pipeline | Forward RMSE 0.2041 to 0.1882; ablation E against A: 0.2124 against 0.2640 feasible, 0.4113 against 0.4374 design. B4 (ensemble + SHA, no VWCC) matches B2/B3 in FDTD. | Supported on the surrogate side. |
| A simplified pipeline (ensemble + SHA + RMSE-only discrete search, B5) lowers the FDTD design-target error | B5 minus B0: design -0.0208 (CI -0.0368 to -0.0050, 9W 3L); B5 minus B3: -0.0192 (CI -0.0325 to -0.0061, 9W 3L); B5 minus B4: -0.0203 (CI -0.0332 to -0.0085, 11W 1L). | Supported on design targets. The gain comes from the discrete search, not the uncertainty term. |
| Multiplexed supercell devices work, and the full method makes them work better | Phase E, all four channels: B0 passes 2/4, B3 passes 3/4 (highest single channel 5.34% at 670 nm yy), the random-flip control B1 passes 4/4. B2 not run (budget). | Partially supported. B3 and B1 clearly beat B0, but the control B1 is not inferior to B3, so the demonstration does not by itself show a benefit of uncertainty-guided refinement. |
| The stored dataset labels match the repository FDTD model | Pooled MAE 0.3385 against 0.3634 for a null predictor (8 pilot rows). | Not supported. This is the most serious issue: every network is trained against labels the solver does not reproduce, so the absolute FDTD error (about 0.42 to 0.53) is dominated by the label mismatch. |

## Why the evidence is also limited where it is positive

1. The Phase B sample is now 12 feasible and 12 design targets (stages 1 and 2), one random seed set, one reduced-template solver setting.
2. The mean transmitted amplitude is about 0.0014 for all six methods, so the compared structures differ little in efficiency.
3. The supported B5 gain on design targets is about 0.02 on an error of 0.49 to 0.51, roughly 4%.
4. Phase E has one simulation per device and no repeats, and only 8 of the 60 output elements are constrained.

## Options for discussion

A. Reframe the paper as a negative or benchmark result. Report that a self-consistent pipeline with an ensemble improves the surrogate-side error, that SCID without UGR gives a small FDTD gain on feasible targets, and that VWCC, UGR and the supercell demonstration did not hold up under independent FDTD checks. This is fully supported by the current data. It is a weaker paper but an honest one, and suits a journal that accepts negative results or method-validation papers more than ACS Photonics.

B. Spend the remaining effort on the label mismatch first. Find out why the repository FDTD model does not reproduce the stored labels (geometry convention, material model, monitor and normalisation, mesh), fix it or retrain the networks on labels the solver does reproduce, then repeat Phase B. If the mismatch is a bug in how we rebuild the geometry, the whole error floor changes and the B3 result could change in either direction. This is the largest scientific uncertainty and I would do it before anything else.

C. Run Phase B stage 2: done. The simplified pipeline B5 now beats B0, B3 and B4 on design targets (see reports/results_narrative.md), and B2/B3/B4 do not beat B0 on design targets.

D. Fix Phase E properly: the y-polarised channels are now run (all four channels evaluated). A repeat per device (about 4 EM hours per polarisation) would strengthen the evidence but exceeds the budget (23.62 of 24 hours), so it needs a new budget.

E. Drop the uncertainty-guided refinement and the VWCC from the claims and keep only the ensemble plus SHA plus discrete search. This simplified method is now B5, and it is the only pipeline with a supported FDTD gain (on design targets). Making this the main claim would give the paper a positive result, but it changes what the paper is about, so it needs your decision.

My recommendation: B first (cheapest way to find out whether the negative results are real or caused by a mismatch); if the mismatch is confirmed as a solver limit, pursue A (negative/benchmark framing) or E (simplified pipeline) depending on how much you want a positive result. Option D depends on your budget.

## What I cannot decide for you

Whether to approve extra EM hours beyond the 24 hour cap, and whether the paper should be reframed. Both change the scope of the study.
