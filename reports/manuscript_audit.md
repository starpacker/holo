# Manuscript audit (Phase A2), working draft

Sources: `paper/SCID.docx` (text extracted to `results/paper_text/SCID.txt`, 87 paragraphs, 12 images) and `paper/SI.docx` (`results/paper_text/SI.txt`, 91 paragraphs, 7 images). Status labels follow the plan: `verified`, `needs new evidence`, `remove`. Nothing has been re-run yet, so no number below is marked `verified` unless it was checked directly against a file in the repository.

## A. Inconsistency table from the plan

| # | Location | Finding from the extracted text | Status / resolution |
|---|---|---|---|
| 1 | Main title (line 1) | Title contains the stray string `63.3Cycle`. The 63.3 is the pixel accuracy from the Results section. | Fix in rewrite. |
| 2 | SI title | VERIFIED in `results/paper_text/SI.txt`: the SI title is still "Transferable Deep Learning Combined With Systematic Optimization Enables Large-Capacity Multiplexing Holography". | Replace the SI entirely (Phase G2). |
| 3 | Main, Results "SCID Framework" and "Network" | Text says the optical response is 24-dimensional (12 channels x sin/cos). Another paragraph says 60-dimensional (3 wavelengths x 4 polarizations x 2 components, which is 24, not 60). The 150-dimensional 30-channel input is not explained. Repository data: `opr_*.txt` has 20 floats per wavelength, which is 10 polarization angles x (sin, cos). 3 x 20 = 60. So 60 is the stored dimension and "4 polarizations x 2 = 24" is a different, subset description. | `needs new evidence`. Define channels once from the data schema (see audit.md). |
| 4 | Main, forward model | Manuscript: 10-model CNN ensemble, two conv layers (16 and 32 channels, GELU), MLP with 160 hidden units and LayerNorm, 355K parameters, batch 512. Repository `train_for.py`: Conv(1->8)+BN, Conv(8->16)+BN, MaxPool, FC 144-256-128-64-60, sigmoid, batch 64, MSELoss. The two descriptions differ. Whether the ensemble code exists in the repo is not yet checked. | `needs new evidence`. Locate the ensemble code or retrain a small ensemble within budget. |
| 5 | Main, inverse model | Manuscript: 4-layer residual MLP with 256 hidden units, LayerNorm, dropout 0.1, about 1.08M parameters, temperature-scaled sigmoid. Repository `train_back.py`: FC 60-64-128-256-576, reshape 16x6x6, two conv layers, sigmoid. The two descriptions differ. | `needs new evidence`. |
| 6 | Main, dataset paragraph | "Phases are encoded as sin and cos" matches the data (verified, circle test on `opr_*.txt`). "Reflectivity" is said to be included in the 60-dim vector in one place, but the data contain phase only. | Correct the text; phase-only is `verified`. |
| 7 | Main, dataset paragraph | Geometry: 6x6 pixels of 60 nm, 60 nm margin, 480 nm period, 30 nm Au, 100 nm SiO2, 100 nm Au, Si. Not yet checked against the .fsp. 44,033 samples is `verified` (line count of `st_36.txt`). | Geometry: `needs new evidence` (Phase A1.2). Count: `verified`. |
| 8 | Main, split | "90% randomly selected for training, 10% for testing", 39,630 train and 4,403 validation. `train_for.py` shuffles without a seed. 44,033 x 0.9 = 39,629.7. | The split cannot be reconstructed. `needs new evidence`. |
| 9 | Main pp. 4 and 9 | Pixel accuracy 63.3% with the reference baseline given as 60.2% in one paragraph and 66.2% in another (the 63.3% model is below the 66.2% baseline). | Pixel accuracy is a diagnostic only because the inverse mapping is not unique. Report one number or remove. |
| 10 | Main Fig. 2 and text | Text samples phases at pi/2 intervals and obtains 3^12 = 531,441 combinations. pi/2 spacing over [-pi, pi] gives 4 distinct values (or 5 with both ends), not 3. | `needs new evidence`. Confirm the actual grid; `3^12 = 531,441` itself is arithmetically correct. |
| 11 | Main Figs 3-5 | "Longer wavelengths are inherently harder" (RMSE 0.125, 0.185, 0.207 for 530/670/800 nm). The data cannot show "inherent". Weighted vs unweighted metrics are not distinguished. Binariness is stated as 0.470 at epoch 61 in the SHA paragraph and 0.726 for Full SCID in the ablation paragraph. | Remove "inherently". Recompute all per-wavelength RMSE with one unweighted metric. |
| 12 | Main Figs 5, 7, 8 | Ablation: VWCC-only RMSE 0.250 is lower than SHA-only 0.256, and the text says full SCID has "the lowest binary RMSE among all configurations without UGR" while the headline full-SCID value is 0.2528 (> 0.250). The two statements conflict. The "40.4%" combines different metrics (binary RMSE 0.291 vs refined 0.1734, with UGR and its evaluation budget undefined). The "31.4% from UGR" is a different pair of numbers (0.2528 -> 0.1734). | `needs new evidence`. Recompute every number from one script. Remove the cascading-improvement narrative. |
| 13 | Main, Fig. 7 caption | Fig. 7 value 0.1482 (plan) is not in the extracted text; UGR curves differ between figures. | Trace to a saved artifact or remove. |
| 14 | Main Fig. 9 and "Self-Consistency Bound" | The bound formula is missing from the extracted text. The text calls it a "rigorous theoretical guarantee" and says it "holds across the validation set". The third term is the surrogate error on the ground-truth structure, not at the designed structure. | `remove`. Replace by the triangle inequality at the designed geometry (Phase D2). |
| 15 | Abstract, Intro, Results, Discussion, Conclusion | "fundamental lower bound set by the forward surrogate accuracy", "No further improvement is possible", "the inverse problem is effectively solved", "98.6% of the surrogate RMSE". The forward validation RMSE is evaluated on dataset geometries, not on optimizer-selected ones, so it is not a lower bound. | `remove` all of these statements. |
| 16 | Abstract, Intro, Results "Network Performance" | "Reciprocity (r_xy = r_yx) makes it physically impossible for a unit cell to satisfy arbitrary phase targets" and "the paradigm of designing cells independently is fundamentally flawed". Reciprocity removes one complex entry, which does not prove infeasibility. The finite binary geometry and passivity limit the response set. Also, the claim that the network "learned the physical limit" is not shown. | `remove` or restate per Phase D1. |
| 17 | Main, RCWA section | Claims 3 rounds x about 2,000 RCWA structure/response pairs (about 6,000), RMSE 0.176 -> 0.162 and refined RMSE 0.173 -> 0.160. Abstract and Intro call it "RCWA-in-the-loop". No RCWA package was found on this machine and no RCWA labels or logs are in the repository so far. Whether the run happened and where its held-out labels are is unknown. Also, refined RMSE 0.160 is below the RCWA "accuracy floor" statement. | `needs new evidence`; default is to `remove` the numbers and the abstract claim unless logs are found (Phase C2 is optional). |
| 18 | Main Figs 10-11, SI S1-S5 | Oil index 1.44 in the main text; the plan says SI uses 1.51. The plan's "1060 vs 1064 nm" mismatch was NOT confirmed by a targeted text search: "1064" appears in neither extracted file, SI.txt mentions 1060 nm (and 1100, 1310, 1550 nm), and SCID.txt has no 1060/1064 value (it mentions 530, 670, 800 and 1550 nm). Embedded images were not OCR-checked. The oil index mismatch (1.44 main vs 1.51 SI) is verified. The main text says transfer learning retrains "the last fully connected layers", while the 30-channel paragraph says "only the input layer and final residual block" were retrained, which matches neither the repository CNN nor each other. Channel definitions: the 30-channel case says "10 polarization channels include all combinations of 4 linear states under co- and cross-polarized conditions", which is not enumerated. | `needs new evidence`. Phase F. |
| 19 | Main "System-Level Holographic Metasurface Design" | Correlation 0.85 (12 ch), 0.82 (30 ch), 0.81 (12-ch mimic), 0.76 (40 ch) with crosstalk 0.18, 0.22, 0.20, 0.25. These are image correlations from an FFT/LPA pipeline, not full-wave results. "Phase arrays by 2D Fourier transform" is stated, but the Gerchberg-Saxton/iterative step is not mentioned. | Label as LPA/surrogate calculations. Provenance `needs new evidence`. |
| 20 | "mean correlation 0.76 ... 40 independent channels" in the Abstract | "Independent channels" is wrong; these are multiplexed readout channels. | Fix wording. |
| 21 | References | Numbering is out of order: [11] appears before [5], and [4] is missing. [11] has no authors or venue. [9] (knowledge distillation) and [10] (DeepONet) are not cited in the text that was extracted. Only 10 entries, with no metasurface-inverse-design literature beyond [3] and [5]. Metadata has not been verified against Crossref. | Rebuild and verify in Phase G3. |
| 22 | Author block | `Author Names` is a placeholder. | Do not invent. List in AUTHOR_REVIEW_REQUIRED.md. |
| 23 | Duplicate sections | The pixel-accuracy paragraph appears twice (Results "SCID Framework" and "Structure Prediction"), with different baseline numbers. | Merge in rewrite. |
| 24 | Acknowledgments | Grant numbers present. Author-supplied, so keep but mark as unverified. | Author review. |

## B. Additional findings from the dataset checks

- 44,033 rows contain only 42,987 unique geometries and 42,603 classes under 180-degree rotation (`results/phaseA_dup_check.txt`). The manuscript's random 90/10 split therefore leaks near-identical geometries between train and test. Reported test errors are optimistic to an unknown degree.
- The manuscript says "180-degree rotation augmentation" is applied. The data show that rotated partners have a mean response MAE of 0.027 versus 0.337 for random pairs, so the symmetry is physically plausible. The augmentation must be applied to the training split only, after a grouped split.

## C. Claim status summary (first pass)

| Claim | Status |
|---|---|
| Dataset is phase-only sin/cos for 3 wavelengths x 10 angles | verified |
| 44,033 samples | verified |
| Forward ensemble RMSE 0.1758 | needs new evidence |
| Baseline cycle RMSE 0.2908, SCID 0.2528, refined 0.1734 | needs new evidence |
| VWCC reduces MSE by 47.3% (0.0358 -> 0.0189) | needs new evidence (weighted vs unweighted not separated) |
| Fundamental lower bound / no further improvement possible | remove |
| Reciprocity makes the multi-channel phase target impossible | remove |
| Self-consistency bound with 5% violations | remove, replace |
| RCWA-in-the-loop 0.176 -> 0.162 | needs new evidence, default remove |
| 12/30/40-channel holography correlations | needs new evidence |

## D. SI findings (VERIFIED from `results/paper_text/SI.txt`)
- Oil index: the SI (S3 text) uses 1.51; the main text uses 1.44. Unresolved, `needs new evidence`.
- SI figure list: S1 near-field under different polarizations; S2 near-field at different wavelengths; S3 near-field in different environment index; S4 training loss of the 12-channel (Fig. 3c) and 30-channel (Fig. 3d) networks; S5 holograms of Fig. 3c without optimization; S6 loss between target patterns and holograms during optimization; S7 correlation matrices (30-channel Fig. 3d, 40-channel Fig. 4e).
- Figure references in the SI ("figure 3c", "figure 3d", "figure 4e", "Figure 2a") use the old main-paper numbering and must be remapped.
- No code or log for S4-S7 exists in the repository. Their provenance is `needs new evidence`; they are labeled legacy-pipeline figures until regenerated.
- The 1060 vs 1064 nm mismatch is not confirmed: a targeted search finds no "1064" in either extracted text (SI.txt mentions 1060 nm). Embedded images were not OCR-checked.

## E. Code provenance for rows A.4, A.5, A.12, A.13, A.17
A repository search found no VWCC, SHA, UGR, RCWA or 10-model ensemble code and no logs for them (see audit.md item 8). The numbers in those rows cannot be traced to any code or log in this repository. They stay `needs new evidence` and must be regenerated by code written in Phases B and C.

## F. Reported vs reproduced numbers (updated as results arrive)
| Reported value | Reproduced / replacement | Source artifact | Status |
|---|---|---|---|
| Forward RMSE 0.1758 (10-model ensemble) | Single model, rotation-grouped split: 0.2049 test (530 nm 0.1548, 670 nm 0.2100, 800 nm 0.2406). Old checkpoints on this split: 0.1839 and 0.1846, possibly contaminated by the unknown old split. | `results/forward_v0_seed20261202/metrics.json` | not reproduced; replace |
| Baseline cycle 0.2908, SCID 0.2528, refined 0.1734 | not yet evaluated | | pending Phase B/C |
| 0.1482 (Fig. 7), 0.162 after RCWA | no code, log or solver | | needs new evidence; default remove |
