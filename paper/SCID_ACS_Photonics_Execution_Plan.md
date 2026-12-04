# SCID — ACS Photonics Submission Execution Plan

**Target:** ACS Photonics · Full Article  
**Mode:** Autonomous implementation, numerical validation, and manuscript completion  
**Inputs:** Existing SCID repository, local datasets and checkpoints, existing FDTD installation/projects, `SCID(1).docx` (main manuscript), and `SI.docx` (Supporting Information).  
**Scope:** Computational photonics only; no fabrication or laboratory measurements.  
**Version:** 1.0 · December 2, 2026

## 0. Mission and operating contract

Complete the existing Self-Consistent Inverse Design (SCID) study and deliver a scientifically defensible, submission-ready manuscript package for **ACS Photonics**. Do not start a new research project. The deliverables must include actual code changes, executed experiments, archived numerical results, reproducible figures, and revised manuscript and SI files. A design document, a set of unexecuted scripts, a polished abstract, or a promise to run simulations is not completion.

The proposed central claim is modest: **uncertainty-aware and discrete-aware inverse design can improve the reliability of multifunctional metasurface design when a learned forward model is imperfect, with improvements assessed using independent electromagnetic calculations and demonstrated on a small multiplexed optical device.** Retain only the parts of this claim supported by the final results. Cycle consistency itself, temperature annealing, ensemble uncertainty, and local search are established ideas; do not claim that they are individually new inventions. Establish the contribution through a fair comparison and a photonic application.

### Non-negotiable rules

- Reuse existing data, geometry, material definitions, trained weights, scripts, and working solvers. Discover actual paths and interfaces; do not assume the repository layout below already exists. Preserve originals; make changes on a new branch or in a clearly versioned working directory. Do not overwrite raw data/checkpoints or prior results.
- No 200 × 200 meta-atom full-device FDTD; no new large dataset; no major model redesign; no physical fabrication. Do not download large datasets/checkpoints or purchase software. Use the existing FDTD solver first if it is working; use RCWA only if installed, affordable, and validated. Do not spend substantial effort implementing an electromagnetic solver from scratch.
- Execute phases in order, with intermediate evidence and resume-able artifacts. Do not stop after planning or after a successful smoke test. Run all required experiments within the cap, including unfavorable results. Optional work must never block the required phases.
- Every quantitative claim and plotted datum must be traceable to a saved artifact and script or a verified original result. Never fabricate, smooth, substitute, or cherry-pick results. Clearly separate measured numerical results, planned experiments, and schematic illustrations. Call simulations simulations, never laboratory measurements.
- Do not tune on the final test targets or use final test solver labels for training, acquisition, model selection, or design refinement. Save target IDs, seeds, evaluation configuration, baseline settings, and fallback rules before comparative testing. Pilot cases are separate. If a protocol changes, document the reason and use a fresh holdout where needed.
- Do not submit to the journal, sign author declarations, upload unpublished data publicly, or claim author approval. Produce the submission package for the authors to inspect.

### Resource limits (default engineering limits, not journal requirements)

The owner has limited resources. Before expensive runs, inventory available hardware, licenses, and existing results; record a budget in `reports/budget.md`. These defaults may be reduced by the actual environment; never silently exceed them.

| Item | Default target | Ceiling / fallback |
|---|---|---|
| Neural training | Reuse weights; short fine-tuning and light ablations | 12 aggregate GPU-hours of new training; no new large models |
| Solver pilot | 6–10 representative isolated unit geometries plus convergence checks | Stop if solver/configuration cannot be validated |
| Independent unit test | 24 frozen targets (12 feasible, 12 design targets); 3–4 methods; deduplicate candidate structures | 12 targets minimum (6+6); report small-sample uncertainty. Target at most ~96 unique new geometries; use verified cached FDTD results where exact matches exist |
| Cross-solver check | 6–10 geometries if both solvers available; 6–12 new FDTD candidates if RCWA is primary, chosen before seeing results | If only validated FDTD is available, do not require RCWA |
| Device demo | One 4 × 4 periodic supercell, 2–4 channels; one baseline plus SCID | Start with 2 channels if pilot predicts excessive cost; finite 8 × 8 FDTD is optional |
| All new EM simulations | Budget from timed pilot | Default 24 cumulative solver job-hours (one wall-clock hour per active solver job, including convergence/retries); aim for one job at a time unless hardware/licenses support more. Hard timeout per job set from pilot; reduce scope instead of exceeding budget |
| Optional RCWA data augmentation | Reuse existing verified runs | At most 200 new structures, only after required work and within EM cap |

The geometry counts are not solver calls: wavelengths, polarizations, meshes, solver restarts, and device configurations add calls. Track actual calls, job-hours, cores/memory, GPU-hours, and cache hits. Do not confuse wall-clock time with CPU core-hours. Reserve roughly 25–35% of the EM budget for the device, 15% for solver convergence and contingency, and the rest for unit validation; adjust after timing pilot. If the budget cannot sustain a valid minimum experiment, report a blocker rather than lower numerical accuracy until an apparent success is obtained. If a core scientific gate fails, do not launch open-ended search for better metrics.

## 1. Phase A — Audit and reproduce the existing project [P0]

### A1. Locate, freeze, and understand the inputs

1. Locate the original manuscript/SI, data arrays, training/inference scripts, FDTD material and geometry projects, model checkpoints, original figure-generation code, and original full-array designs. Record versions, file hashes for key inputs, simulator version, and working commands.
2. Verify actual geometry against the manuscript: nominal 6 × 6 binary Au pattern, 60 nm pixels, 480 nm lattice period, 30 nm patterned Au, 100 nm SiO2 spacer, 100 nm Au reflector, Si substrate. Use actual validated simulation settings if they differ; explain differences. Do not change geometry merely to simplify simulation.
3. Document the exact response schema: wavelength grid, polarization basis and channel ordering, real/imaginary complex coefficients or phase/amplitude/reflectance fields, units, normalization, reference plane, and environmental index. Implement one shared encoder/decoder and channel metadata where possible. Determine what the reported 24-, 60-, and 150-dimensional vectors actually represent from code/data, not arithmetic guesses.
4. Check data shape, missing/NaN values, duplicate geometries, rotations, train/validation/test identities, and augmentation ordering. Group exact duplicates and valid 180°-rotation equivalents before assigning holdout splits; verify the physical symmetry and transforms with the recorded polarization convention. Do not assert a leakage-free split for existing checkpoints without evidence. If necessary, retrain only the affected lightweight models or reserve fresh geometries not seen by any checkpoint. Do not discard existing data unnecessarily.
5. Establish provenance of every old figure and result, especially main Figures 10–11 and SI S4–S7. If generated with the old tandem pipeline, label as baseline or regenerate with the actual SCID pipeline. Verify whether the RCWA loop (claimed 3 rounds × ~2000 geometries) was actually run and where its held-out labels and logs reside. Existing text or plotted values alone are not evidence of a run.

### A2. Reproduce and correct the numbers

Build a single evaluation script with fixed split/seed and consistent metrics. Reproduce or explicitly replace the currently reported values (e.g., 0.1758 forward RMSE, 0.2908 baseline cycle RMSE, 0.2528 full SCID, 0.1734 refined SCID, 0.1482 in Figure 7, and 0.162 after RCWA augmentation). These are **reported manuscript values, not performance targets**. Trace their distinct metrics, checkpoints, test sets and refinement budgets. Never force a match.

Known inconsistencies requiring a resolution in `reports/manuscript_audit.md`:

| Source | Issue to resolve |
|---|---|
| Main title, SI title | Stray `63.3Cycle`; SI still has old transferable deep learning title |
| Main pp. 3–4; SI S2 | 24 vs 60 input dimensions; 30-channel 150 dimensions; old vs new architectures; incorrect pooling/reshape description |
| Main pp. 4, 9 | Baseline pixel accuracy 60.2% vs 66.2%; structure matching is secondary because inverse mapping is nonunique |
| Main Fig. 2 and text | π/2 phase sampling vs 3^12 combinations; confirm actual phase grid and labels, caption all panels |
| Main Figs. 3–5 | Reconcile wavelength-dependent RMSE; no unsupported claim that longer wavelengths are inherently harder; verify weighted vs unweighted metrics, binariness trajectory and epoch selection |
| Main Figs. 5, 7–8 | VWCC-only can have lower RMSE than full SCID; different UGR curves; misleading waterfall and incremental-improvement claim |
| Main Fig. 9 | Missing formula, inverse-structure error bound not justified, ~5% empirical violations; see Phase D |
| Main RCWA section | Evidence for claimed 6000 new labels, convergence, held-out FDTD error, and runtime |
| Main Figs. 10–11; SI S1–S5 | Current vs legacy pipeline, 1.44 vs 1.51 oil index, 1060 vs 1064 nm, old figure references, odd transfer learning loss curve, channel counts and actual channel definitions |
| References and writing | Missing/incorrect numbering and metadata, duplicate sections, vague optimization description, claims stronger than evidence |

**Gate A:** Repository and solver inputs are identified; audit table assigns each existing central claim `verified`, `needs new evidence`, or `remove`; executable commands and a frozen evaluation protocol exist. Report discrepancies instead of silently changing them. Deliver `reports/audit.md`, `reports/manuscript_audit.md`, `reports/budget.md`, `experiments/protocol.*` and `results/manifest.*`.

## 2. Phase B — Independent electromagnetic validation [P0, highest scientific priority]

### B1. Establish a usable electromagnetic reference

Use the existing FDTD implementation as the preferred reference because the original data were generated by FDTD. If working RCWA is available, benchmark it against the FDTD reference before using it for scale or augmentation. It is acceptable to use just one validated solver for the entire required workflow.

- Validate a small preselected pilot of 6–10 patterns spanning fill fraction, anisotropy and strongly varying response. Include simple reference structures (e.g., empty top pattern or uniform film if available) to verify reference-plane phase and reflection conventions.
- Match layer thicknesses, dispersive optical constants, environment, periodic unit-cell boundaries, excitation, polarization normalization and phase reference. Extract the complex Jones coefficients from two independent basis excitations at required wavelengths, where supported; derive other linear channels algebraically. Do not rerun for all polarizer combinations when unnecessary.
- Test FDTD grid/time/PML convergence (as applicable) or RCWA harmonic truncation on representative geometries. Check power balance, passivity, reciprocity in the appropriate port/basis convention, and solver errors. Distinguish reflection amplitude |r| from reflectance |r|².
- Practical pilot tolerance: aim for change in complex-coefficient RMS ≤0.03 between two successive numerical resolutions, and ≤0.05 RMS between RCWA and FDTD on matched configurations (absolute dimensionless coefficients for power-normalized ports). These are initial engineering targets, not universal solver standards. Document actual errors and convergence. If differences are comparable to the claimed method gain, refine within budget or use FDTD as reference and omit RCWA comparison claims. Do not merge incompatible labels.
- Save geometry bits, wavelengths, material data or reference, complex coefficients, convergence logs, simulator settings, and runtime. Implement cache keys incorporating geometry AND solver configuration; a geometry match alone is insufficient.

### B2. Run a matched unit-level comparison

Freeze 24 test targets (minimum 12 if the pilot requires reduction): half known-realizable optical responses from withheld FDTD structures and half predeclared application/phase targets or constrained complex targets. These two regimes must be reported separately: the latter may be outside the feasible set. Avoid targets selected because SCID performs well. A fixed holdout FDTD response is a target, not a license to look up its hidden geometry; keep the geometry out of design/model selection and exclude it from the lookup library.

Run the following methods for the same targets and the same output geometry constraints. Prefer existing checkpoints where their training protocol is comparable:

| ID | Method | Role |
|---|---|---|
| B0 | Conventional cycle/tandem inverse network, with VWCC/SHA disabled | Matched neural baseline; document actual training objective |
| B1 | B0 + ordinary greedy or random-priority bit-flip search | Controls for extra test-time compute |
| B2 | SCID (VWCC + SHA, no UGR) | Tests improved training |
| B3 | SCID + UGR | Full proposed method |

Nearest-neighbor retrieval from the training library is a cheap optional numerical baseline; evaluate with independent EM labels only if already cached or within budget. If costs are prohibitive, retain B0, B1 and B3 in independent EM testing and run B2 on the surrogate holdout; explain this limitation. For B1 vs B3, match the same frozen forward ensemble, candidate evaluation count (not just number of steps), target loss, and seed protocol. Choose a modest fixed budget (e.g., 180 candidate evaluations per target) after pilot; count each ensemble member evaluation and distinguish batch throughput. Keep the same budget for all comparable search methods. No new model families are required.

For each resulting unique binary geometry, evaluate using independent FDTD or verified RCWA, with a fixed subset independently cross-checked by FDTD when RCWA is the primary solver. Choose the cross-check subset before viewing comparative results. Reuse existing FDTD labels only if geometry, physical settings and provenance are exact, and keep them outside optimizer access. All methods use identical independent evaluation and paired targets.

**Metrics:** Report actual optical target error using the same unweighted encoding and channel set for every method; separately report surrogate cycle error, surrogate discrepancy on the designed geometry, complex reflection RMSE where a complex target is specified, circular phase error (with low-amplitude phase threshold fixed beforehand), amplitude/reflectance error where defined, per-wavelength/channel errors and runtime. If a target specifies phase only, do not invent a target amplitude; separately report reflected power and low-amplitude fraction. Never mix weighted training losses with unweighted evaluation or compare different response representations as though identical.

Report paired per-target results, mean/median, uncertainty (e.g., paired bootstrap CI), and number of wins/losses; show both feasible and design target regimes, including failures. A small sample is not definitive statistical evidence. Use raw data to produce a main-figure panel showing independent EM results alongside surrogate results.

**Gate B:** The full method must show a meaningful improvement in the independent physical metric over the conventional baseline, with no hidden degradation across channels. The comparison with equal-budget B1 determines whether UGR adds value beyond ordinary search. No fixed improvement percentage is required; if the improvement is small or uncertain, describe it accurately. If improvement exists only on the surrogate or full SCID does not outperform B1, remove the corresponding superiority claim. Allow one focused, documented corrective pass (bug, encoding mismatch, or surrogate exploitation), with a fresh holdout if needed and within budget. If the central method claim remains unsupported, mark `NOT READY — scientific evidence` and complete an honest revised draft/report; do not manufacture a passing result.

Deliver `results/unit_validation/` with frozen target IDs, binary designs, raw electromagnetic responses, evaluation CSV/JSON, timing, configs, and scripts. Cache all expensive solver outputs.

## 3. Phase C — Minimal method ablation and optional solver feedback [P0/P1]

### C1. Reuse the holdout and existing models for ablations [P0]

- On the frozen labeled holdout (using cached labels for forward prediction), compare single forward model vs ensemble and report the per-wavelength unweighted prediction error. Verify whether 180° augmentation is appropriate and applied only to training data. Use existing valid checkpoints; avoid training 10 new ensemble members simply to repeat old work.
- Compare baseline, VWCC only, SHA only, and VWCC+SHA using the same architecture, split, optimizer protocol, regularization (unless the ablation explicitly changes it), and evaluation metric. Use existing reproducible runs or short fine-tuning/training as necessary. Two seeds are a target for cheap reruns of missing configurations; one seed with explicit limitation is acceptable under the cap. Do not rerun every configuration in the electromagnetic solver. Reuse Phase B physical comparisons.
- For VWCC, verify implementation: variance definition, epsilon, whether weights are normalized/clipped, and whether gradients propagate through weights (risk of increasing uncertainty to reduce loss). If implementation is defective, make one minimal fix such as stop-gradient and normalized weights, record it, and evaluate consistently. Check uncertainty/error association per wavelength and overall using held-out reference labels; report unweighted overall and worst-channel metrics. A smaller weighted objective does not establish a better physical design.
- For SHA, measure soft versus binary error and binariness at selected checkpoints. State the actual schedule and checkpoint rule; do not claim monotonic behavior without evidence.
- For UGR, compare uncertainty-ranked flips against ordinary/rand-priority flips starting from identical structures in a cheap surrogate-only ablation; additionally use B1 versus B3 for the end-to-end equal-budget comparison. Count candidate evaluations. Report no-UGR vs UGR and convergence curves; remove claims unsupported by equal-budget results. Confirm monotone surrogate acceptance, actual binary outputs and deterministic replay under fixed seeds.

Output one consolidated ablation table and compact supporting plots. Do not require all 2^3 combinations or an exhaustive hyperparameter sweep. Pixel accuracy is at most a diagnostic, not the primary performance criterion.

### C2. RCWA-in-the-loop [P1, optional]

If the original three-round experiment is reproducible and the solver labels are compatible, retain it with a real acquisition/held-out learning curve, fixed FDTD reference set, actual sample counts, and cost. If useful and affordable, compare a single small acquisition round (e.g., 100 uncertainty-selected vs 100 random new labels, disjoint from test data) from the same initial model and training budget. Evaluate on frozen independent FDTD labels, and do not claim FDTD improvement from RCWA-only evaluation.

If these data, solver, or budget are unavailable, **omit the RCWA-in-the-loop result and all associated abstract/conclusion numbers** (or identify it explicitly as future work). Do not implement a new active-learning research project. Independent EM verification is P0; the iterative loop is not.

**Gate C:** All retained method modules have auditable ablations and accurately scoped claims. Missing optional results are removed or explicitly qualified. New neural training remains under cap.

## 4. Phase D — Correct physics and theory [P0, mostly analytical]

### D1. Jones-matrix consistency and realistic optical objectives

In a consistent reciprocal reflection port/basis convention for the studied structure, write J = [[r_xx, r_xy], [r_yx, r_yy]], with r_xy = r_yx at the appropriate normal-incidence configuration. State the basis/sign convention; do not generalize to all geometries, incidence angles, or nonreciprocal media. The same four co-polarized linear projections satisfy

```
r_0 = r_xx; r_90 = r_yy
r_+45 = (r_xx + r_yy + r_xy + r_yx)/2
r_-45 = (r_xx + r_yy - r_xy - r_yx)/2
r_+45 + r_-45 = r_0 + r_90
```

The last relation follows from linear projection even without reciprocity. Reciprocity reduces the independent complex matrix entries in the specified basis; it is not by itself a proof that all phase-only targets are impossible. Finite binary geometries, passivity and coupled amplitude/phase responses constrain the feasible set. Avoid claiming arbitrary phase infeasibility from complex degree counting alone. For 12/30/40 channels, use **multiplexed readout channels**, not independent complex degrees of freedom. Enumerate exact input/output polarization pairs and check for reciprocal or sign-equivalent intensity channels. Correct or remove duplicated/mislabeled channels.

Use cached FDTD and surrogate responses to measure the complex projection residual, where amplitudes and phases are available. If the existing surrogate predicts Jones entries, derive all channels from them. Otherwise, report the inconsistency or use a simple common projection/decoder only if necessary and if evaluated fairly. A new Jones-constrained neural architecture is not required. Do not reconstruct missing complex amplitudes by assuming unit amplitude except in a clearly labeled phase-only idealization.

### D2. Replace the invalid lower-bound claim

Let f be the numerical electromagnetic reference, fhat the surrogate, p the continuous inverse output, s = B(p) the thresholded binary design, and y the target in one consistent response representation/norm. The always valid pointwise result is

```
||f(s) - y|| <= ||fhat(s) - y|| + ||f(s) - fhat(s)||.
```

If fhat is L-Lipschitz between p and s, a conditional extension is

```
||f(s) - y|| <= ||fhat(p) - y|| + L ||s - p|| + ||f(s) - fhat(s)||.
```

This is an upper bound on **optical response error**, not an inverse geometry error bound, and the last term is evaluated on the actual designed geometry, not the original target-generating structure. Forward validation RMSE is not a lower bound on cycle RMSE, nor a uniform bound on surrogate error at optimizer-selected points. Do not infer that 0.1734 vs 0.1758 establishes optimality. Remove all `fundamental lower bound`, `no further improvement possible`, and `inverse problem solved` claims. Do not estimate L from test samples and present it as a global certified constant; if an empirical estimate is retained, label it as such. A short correct derivation in SI is sufficient; no new theoretical framework is needed.

Optional diagnostic: plot actual independent target errors against pointwise cycle + surrogate errors using Phase B data, or simply report the two error components. The triangle inequality itself is not an independent performance guarantee or a novel theorem. Delete or replace the original Figure 9.

**Gate D:** Mathematical claims have correct quantities and assumptions; no unqualified reciprocity/independence, geometry-identifiability, or error-floor claim remains.

## 5. Phase E — Small full-wave multifunctional device [P0]

### E1. Required demo: wavelength/polarization-multiplexed reflection beam steering

Keep the original 6 × 6 binary meta-atom, lattice pitch and material stack. Do not attempt full-wave reconstruction of a 200 × 200 hologram. Design a **4 × 4 periodic supercell** (16 distinct or repeated meta-atoms; nominal lateral period D = 1.92 µm) with normal incidence. This is a periodic beam-steering demonstration, not a finite holographic device.

Preferred four-channel task (if pilot predicts it is affordable):

| Channel | Vacuum wavelength | Input/output analysis | Desired reflected order (m,n) |
|---|---:|---|---|
| 1 | 670 nm | x → x | (+1,0) |
| 2 | 670 nm | y → y | (−1,0) |
| 3 | 800 nm | x → x | (0,+1) |
| 4 | 800 nm | y → y | (0,−1) |

In air at normal incidence, these first orders propagate; expected polar angles from the surface normal are about 20.4° at 670 nm and 24.6° at 800 nm for D = 1.92 µm. Use the actual lattice and medium for final angles; verify Fourier/order sign conventions. For the lower-cost fallback, use just channels 1 and 2 in the same 4 × 4 supercell at 670 nm. The choice of 2 vs 4 channels is based on pilot cost and feasibility, fixed before final comparisons; report any failed higher-channel attempt. If useful, choose an alternate validated wavelength from the existing dataset during pilot, then freeze it. Do not swap to arbitrary easier tasks after observing test comparisons.

### E2. Design and execute

1. Generate analytical phase gradients targeting the chosen diffraction orders, taking care with the sign convention. Use the existing inverse network to generate the binary geometry array. For non-target model channels use the same documented completion/masking strategy for every method; do not silently fill arbitrary extra constraints differently for SCID.
2. Compare at least two device designs under identical geometry, channel targets and solver settings: **conventional matched tandem/local design** and **SCID**. If the paper claims global optimization is the source of improvement, compare both methods with the same global objective/search budget, plus before/after variants via the cheap local periodic approximation (LPA). If only SCID+global vs baseline-local is compared, label the result as a combined-pipeline comparison, not isolated SCID benefit. Where affordable, use a matched global baseline in the full-wave check.
3. Use existing surrogate/LPA for initialization and affordable device-level optimization. Optimize the device's desired diffraction-order power with an identical loss, passivity-aware complex response and fixed budget for all relevant arms; prefer reusing the existing FFT-based global optimization. Clearly document the variable being optimized (target phase, logits, or binary structures) and how it is binarized. Avoid new optimizer research. Record predicted diffraction spectra before independent solver evaluation.
4. Export the entire **assembled** supercell to FDTD (periodic x/y boundaries, appropriate z absorption/ports, source and reflected field monitor) or converged RCWA with supercell period and actual patterned layer. Simulate all cells together, with genuine spatially varying unit geometries. Independent periodic single-cell responses followed by FFT are LPA, **not** full-wave verification of the assembled device. For each excitation extract reflected power in propagating diffraction orders and polarization components. Convergence-check a representative device/channel, including harmonic order for RCWA or mesh/runtime for FDTD. Retain settings consistently across baseline and SCID.
5. Plot actual geometry, desired and computed diffraction-order spectra, target efficiency, undesired power, polarization leakage and comparison with LPA. Define absolute target efficiency as desired-order, desired-polarization power divided by incident power across the supercell. Report total reflectance and absorption/transmission as applicable, plus competing designated order power or leakage ratio with a clear denominator. Confirm energy normalization and no unexplained nonphysical values. Report each channel, including the worst.
6. Optional only: if resources remain, repeat/tile the design in an 8 × 8 finite array and simulate using FDTD, with a finite incident beam, matched background/reference, near-to-far transformation and explicit incident-power convention. Do not require this for completion; do not claim edge/finite-size validation from a periodic supercell. Do not use a metalens or a second demo unless already available and verified.

**Gate E:** At least one affordable multiplexed device has converged full-wave results, actual binary geometry, identifiable desired output order in each retained channel, and nontrivial absolute efficiency; report any weak channels and competing orders. As a project screening criterion (not ACS policy), aim for the desired order to be the strongest co-polarized propagating order per channel and at least ~1% absolute target efficiency per channel; this modest floor is not a high-efficiency claim and may not be sufficient for a compelling device. Report the baseline, improvement or trade-off and actual solver error. If this gate fails, try the predeclared two-channel fallback once if budget permits; otherwise report the failed demo and mark the central device claim unsupported. No need to fabricate or to scale up the geometry.

Deliver `results/device_demo/` with full array bitmaps, configs, exported geometry/project scripts, solver logs, raw order powers, plots and LPA-vs-full-wave comparison. Archive failed designs as well as retained ones.

## 6. Phase F — Retain and validate the large-scale holography application [P0 for provenance; P1 for extensions]

The existing large holograms are valuable illustrations of scalability, but do not replace Phase E. Retain the smallest set that actually supports the paper.

- **12-channel case [P0 if original assets are available]:** recover the 200 × 200 array, target images, actual model/optimization code, and optical propagation assumptions. Regenerate the original result with the final SCID implementation or establish reproducible provenance from an equivalent verified implementation. Evaluate conventional tandem and SCID with and without the same global optimization using the inexpensive LPA pipeline. The original manuscript's phase extraction (Fourier transform vs Gerchberg–Saxton or other iterative algorithm) must match the implementation. Save each final binary layout and per-channel result.
- Use complex amplitude and phase responses when available, not a phase-only mask presented as a realistic optical simulation. Use correct angular/polarization sampling and incident-field normalization; include propagating-order limits and element radiation/power normalization assumptions. Report Pearson image correlation and per-channel/worst-channel values, unnormalized reflected power, and estimated power directed into a defined image ROI where the model supports defensible power normalization. If the available FFT calculation cannot give absolute physical diffraction efficiency, report an explicitly model-dependent normalized ROI power fraction and explain that limitation; reserve verified absolute efficiencies for Phase E. Distinguish image-correlation off-diagonal scores from optical power crosstalk.
- **30/40-channel cases [P1]:** retain only if the actual geometry, model, channel definitions and result generation can be verified. Do not add new channel counts. The 40-channel oil/air example is not mandatory; if kept, verify the oil index, vacuum wavelengths, training/test split and correspondence of the old figure to the final method. For transfer-learning claims, compare from-scratch and transferred models at just two fixed dataset sizes (e.g., 500 and 2000 structures) with an identical held-out oil test set, using existing data and checkpoints. If the comparison is not feasible, describe the example as adaptation or omit the claim that transfer saves data. Move full channel montages and detailed transfer results to SI.
- Any unverified historical example should be removed or accurately identified as a prior-method comparison with proper attribution and provenance. Check whether it has already been published, posted or submitted elsewhere; follow ACS prior-publication and permissions policy. Never reuse old figures as proof of newly implemented SCID.

**Gate F:** For each retained holography claim, provenance is verified; figures are labeled LPA/surrogate-based calculations, with no suggestion that the entire device was simulated by FDTD or fabricated. If assets cannot be recovered, the small full-wave demo can be the sole device result and the manuscript must be reframed accordingly. Do not spend new EM budget on a larger hologram.

## 7. Phase G — Rewrite the article and Supporting Information [P0]

Start final writing after the core experiments and physics audit are complete. Preserve the scientific content that survived verification, not the organization or wording of the draft. Write in professional, concise English, appropriate for an optics audience rather than an ML conference. Do not inflate the novelty of established numerical or ML methods. A suggested title, to use only if independent EM validation succeeds, is **Physics-Verified Self-Consistent Inverse Design of Multifunctional Metasurfaces**. If the evidence is narrower, choose a more precise title.

### G1. Main text and figures

Aim for ~3,500–5,000 words of main text (an internal target, not a journal word limit), five or six multipanel main figures, and no more than ten total main-text figures/tables/schemes. Avoid long repetitive sections devoted to each of VWCC, SHA and UGR.

| Main section | Content and required evidence |
|---|---|
| Abstract | Problem, actual method, independently verified numerical result, device demonstration and scope. No unsupported percentages, citations, or specialized acronyms. Write last. |
| Introduction | Multifunctional metasurface design, feasibility and learned-model limitations, prior tandem inverse design and global hologram optimization; what SCID adds and why it matters to photonics. Cite verified literature. |
| Results 1 | QR-code meta-atom, physical response constraints, surrogate and SCID workflow. |
| Results 2 | Forward accuracy and ensemble uncertainty, matched baseline/ablation, independent unit-level electromagnetic results. Explain discrepancies rather than hiding them. |
| Results 3 | Small full-wave multiplexed device; absolute efficiencies, orders, leakage, baseline comparison and LPA discrepancy. |
| Results 4 (if supported) | Verified large-scale holography using LPA; global optimization comparison; optional adaptation or RCWA feedback. |
| Discussion and Conclusion | Physical interpretation, what improves and what does not, practical computational cost, solver/geometry and locality limitations, no experimental fabrication/measurement, and a restrained summary. |
| Methods | Dataset generation/splits, geometry and optical constants, simulator settings/convergence, polarization and response encoding, network/training, test-time search budgets, global optimization and independent evaluation. Keep enough detail to understand the evidence; delegate exhaustive settings to SI. |

Provisional main-figure allocation (modify after results):

| Figure | Proposed content |
|---|---|
| 1 | Actual meta-atom and layer stack, Jones response/constraint, overall SCID flow |
| 2 | Forward surrogate accuracy, physical consistency and uncertainty/error calibration; solver agreement if applicable |
| 3 | Matched inverse-design baseline + ablations, paired independent EM errors, optimization cost |
| 4 | Small full-wave device: geometry, target diffraction orders, actual electromagnetic spectra, absolute efficiency/leakage and baseline |
| 5 | Large-scale LPA holography: representative 12-channel result, with/without global optimization, image metric and power metric (if available) |
| 6 (optional) | Only if robust and available: verified RCWA refinement or transfer/environmental multiplexing. If not, omit the figure entirely. |

Use vector graphics or high-resolution raster export, readable labels/units, consistent colors, and descriptive legends. Do not use old low-resolution screenshot plots as final data figures if raw data are available. Every figure caption must state the method, simulation level, channel count, relevant evaluation conditions, and statistics/error bars where appropriate. Clearly identify illustrative diagrams. All data plots must regenerate from stored numbers. All displayed formulas should be typeset, not broken text or screenshots.

### G2. Supporting Information

Replace the existing SI rather than patching its outdated network table alone. Match title, authors, notation and figure citations to the final manuscript. Suggested SI structure:

1. Materials, unit geometry, wavelengths, electromagnetic solver settings, convergence and power/phase normalization.
2. Optical resonance and near-field maps from the existing SI, if actual configurations and normalization can be verified. State whether color scales are shared or individually normalized.
3. Jones-matrix definitions and correct optical response error-bound derivation.
4. Dataset generation, split/rotation handling, network layers, training configurations and checkpoint selection; verified dimensions and parameter counts.
5. Extended ablations, per-channel and paired results, UGR pseudocode, runtime, solver cross-checks and limits.
6. Small device full geometry, diffraction-order data and convergence, plus design/optimization details.
7. Hologram propagation, global objective, original/optimized designs, complete channel images and distinct image/power crosstalk matrices, if retained.
8. RCWA-in-the-loop and transfer-learning details, only if verified and retained.

Number SI sections/figures/tables/equations consistently (S1, S2, etc. as appropriate), and ensure all references to them resolve. Include reproducibility details, not unverified legacy figures. If data are too large for SI, provide machine-readable arrays separately for author-controlled sharing.

### G3. Literature and claims

Verify every bibliographic entry against its publisher/Crossref/DOI metadata; the current numbered list is not reliable enough to reuse verbatim. Check closely related tandem-network metasurface inverse design, uncertainty-aware surrogate optimization, multiplexed holography and local/full-wave metasurface modeling. Specifically check direct precedents for transfer learning plus global optimization and recent end-to-end multichannel holography methods. Discuss similarities and differences honestly. Aim for an adequate focused reference list rather than a citation-count target. Do not implement an unrelated diffusion model merely because it appears in the literature. Cite only works actually inspected and avoid fabricated DOI/reference metadata. Keep a reference verification log.

### G4. ACS Photonics format and ethics checklist

Use the journal's current official [Author Guidelines](https://researcher-resources.acs.org/publish/author_guidelines?coden=apchd5) (checked December 2, 2026; page states updated October 8, 2026). Use the **Article** category and ACS Fast Format for initial review. Recheck the live guidelines before final packaging when internet access is available. Do not confuse the older checklist or Letter requirements with the current Article requirements.

- Article: unreferenced abstract **under 250 words**, without specialist abbreviations; up to six keywords; at most ten main display items; graphical TOC entry. Recommended working abstract length: 170–220 words. These working targets and the five/six-figure layout above are project choices, not extra ACS mandates.
- Supply standard research sections, numbered and embedded figures/equations/tables near their discussion, clean text without review annotations, complete references with article titles, and separate SI. Use ACS numbered references (consistent order of first citation) even though Fast Format permits other complete styles.
- Include an informative SI content statement with file extension before Acknowledgments/References, as specified by the current journal guide. Draft actual-data availability statement; do not promise a public repository or invent a DOI. ACS encourages sharing data needed to reproduce findings. Archive data/code locally pending owner authorization.
- Prepare an original TOC schematic draft for coauthor review and final approval. Follow the linked [ACS TOC graphic guide](https://pubsapp.acs.org/paragonplus/submission/toc_abstract_graphics_guidelines.pdf): ≤3.25 × 1.75 inches, preferably 8 pt sans-serif lettering (at least 6 pt), color TIF at 300 dpi or RGB EPS with fonts embedded/outlined. Label and insert on the final manuscript page as specified. The guide calls for original unpublished artwork created by a coauthor; use editable, data/geometry-based vector drawings for the coauthors to finalize, not unapproved generated art. No journal logos or reused main figure. For other graphics follow the current guide's final-size resolution requirements (color 300 dpi, grayscale 600 dpi, monochrome line art 1200 dpi); retain vector sources.
- Draft a one-page cover letter explaining the photonics problem, specific advance, numerical verification and suitability for ACS Photonics. State that this is a computational study; do not claim fabrication. Include any prior preprint or overlap disclosure as applicable, subject to author verification.
- Preserve only verified authors, affiliations, corresponding author information and grants. The source manuscript contains an `Author Names` placeholder; do not invent the author list, authorship order, conflicts, ORCID, coauthor approval, funding or reviewer identities. Record the missing items in `AUTHOR_REVIEW_REQUIRED.md`. Prepare draft conflict/funding statements subject to verification and author approval. If requested, suggest reviewers based on verified expertise and conflict checks; the authors decide.
- Document actual use of AI-assisted coding, analysis, writing or graphics. The ACS guidelines call for disclosure of text/image generation in Acknowledgments and substantial uses in Methods or another appropriate section; AI tools are not authors. Draft a factual disclosure for author review. Never generate or manipulate research evidence with generative AI. No actual submission or public posting without separate owner authorization.

Official resources:

- ACS Photonics Author Guidelines: https://researcher-resources.acs.org/publish/author_guidelines?coden=apchd5
- ACS manuscript submission / Fast Format: https://pubs.acs.org/pages/manuscript-submission
- ACS TOC graphic guide: https://pubsapp.acs.org/paragonplus/submission/toc_abstract_graphics_guidelines.pdf

## 8. Implementation requirements and repository deliverables

Adapt the following logical structure to the existing repository; reuse working code rather than moving everything just for aesthetics. All paths below are proposed outputs, not assertions about the current repo. Record exact commands and actual paths in the final report.

```text
reports/
  audit.md
  manuscript_audit.md
  budget.md
  reference_verification.md
  claim_evidence.csv
  final_report.md
experiments/
  protocol.yaml                 # frozen splits, targets, methods, budgets, fallback
  ...                           # scripts/configs for evaluation, solver, demo
results/
  manifest.csv                  # artifact paths, hashes, run IDs, configurations
  unit_validation/
  ablation/
  device_demo/
  holography/                   # if retained
  optional_refinement/          # only if run
figures/
  main/                         # publication-quality plots and source files
  supporting/
  ...                           # regeneration scripts
submission/
  manuscript.docx               # editable or equivalent complete LaTeX source
  manuscript.pdf                # rendered author review copy
  Supporting_Information.pdf    # separate submission file
  Supporting_Information.docx   # editable or equivalent source
  TOC_Graphic.tif               # or EPS and editable source
  cover_letter.docx             # or equivalent editable source
  cover_letter.pdf
  AUTHOR_REVIEW_REQUIRED.md
  SUBMISSION_CHECKLIST.md
  README.md                     # submission files and reproduction commands
```

### Required code changes (minimal, testable)

- Centralize the true dataset/response schema, target encoding and complex reflection calculations; prevent wrong channel order, phase wrapping, amplitude/reflectance confusion, and silent dimension mismatch.
- Make split and seed selection deterministic, with a test for duplicate/rotation-equivalent leakage where the symmetry applies. Freeze model/checkpoint IDs in experiment configurations.
- Add or repair a common evaluator and an independent solver wrapper using the existing FDTD/RCWA interfaces; support geometry/config hashing, caching, error handling, resuming and timeouts. Preserve raw outputs, not only summaries.
- Add matched baseline/ablation/search flags and counters, preferably through existing code. Verify binary geometry validity and candidate budget accounting. Avoid architectural changes unless necessary to repair a demonstrated defect.
- Implement or repair the small device geometry export, propagation/order calculation, power normalization and solver evaluation. Unit-test order indexing and analytical phase-gradient sign using a simple known input; test polarization projection identities, phase error wrapping and cache-key sensitivity.
- Make figure generation reproducible. Test that each quantitative claim in the manuscript maps to an artifact and that all numbers use the same declared units/metric. Use a script or a documented reproducible process to render and inspect final manuscript/SI pages; check equations, clipping, captions, references, legibility and absence of draft comments.
- Save code diff/commit hash, dependency versions, execution logs and failed runs. Provide runnable commands for a quick smoke test, cached evaluation and regeneration of the paper figures. No requirement for a new software package, web interface, or full reimplementation.

### Claim-to-evidence table

For every central quantitative or qualitative claim, include columns: `claim_id, manuscript_location, claim_text, metric, split_or_target_ids, baseline, result_artifact, figure_or_table, solver_or_model, script_or_command, status`. Status is `verified`, `qualified`, `removed`, or `blocked`. A claim must not be marked verified solely because a text file or a figure from the old draft states it. This table is the final source of truth for the abstract and conclusion.

## 9. Final acceptance and termination

The agent is responsible for **executing the workflow**, not only proposing it. The final report must summarize the experiments that actually ran, actual compute used, all important numerical comparisons, unresolved failures, file paths, and how the scientific narrative changed. Finish within the resource limits rather than continuing indefinitely.

| Gate | Minimum completion evidence |
|---|---|
| A — Audit | Source inputs discovered and audited; contradictory claims reconciled or removed; evaluation protocol frozen |
| B — Physical inverse design | Matched holdout comparison with independently evaluated EM responses; evidence for retained method improvement claims; equal-budget search control |
| C — Ablation | Shared unweighted metrics, verified module comparisons and timing; unsupported module/feedback claims removed |
| D — Theory | Correct Jones response constraints and optical error bound; no unjustified lower-bound or independence claim |
| E — Device | At least one converged assembled multiplexed supercell full-wave demonstration, with efficiency and competing orders, plus baseline |
| F — Application | All retained large holograms/adaptation data have verified provenance and correct LPA labeling; unverified claims removed |
| G — Paper | Complete revised Article and SI, original TOC draft, cover letter, submission checklist, verified references, claim-evidence mapping, editable sources and rendered review copies |

Final status must be one of:

- **READY FOR AUTHOR REVIEW:** all core scientific and package gates passed; any remaining author-only administrative confirmations explicitly listed. This is not a prediction of peer-review acceptance or authorization to submit.
- **NOT READY — scientific evidence:** a core scientific claim/device gate failed or results are inconclusive. Still deliver all completed work and a correctly qualified draft; explain precisely which claim cannot be made and the minimum further work needed. No endless retries or artificial success criteria.
- **BLOCKED — infrastructure or budget:** missing data, simulator access, incompatible labels, or resource limits prevent a core experiment. Record the attempted command, diagnostic, remaining budget and what is missing. Finish any independent work that remains possible and produce the best honest draft.

Do not mark this goal completed as READY merely because the manuscript looks like an ACS paper. **Formatting compliance and scientific evidence are separate gates.** Once the required work is completed or demonstrably blocked within budget, stop. Optional RCWA refinement, extra channel counts, finite-array scaling, more baselines, and additional demos are not conditions for termination.
