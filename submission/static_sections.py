"""Manuscript sections whose content does not depend on pending EM results.
Every number here is taken from a saved artifact (named in the text of the section or in reports/claim_evidence.csv).
"""


def methods():
    return [
        ("h1", "Methods"),
        ("h2", "Problem definition and data"),
        ("p", "The design target is a 60-element response vector per metasurface unit cell: the co-polarized transmission phase "
              "at three wavelengths (530, 670 and 800 nm) and ten linear polarization angles, stored as (sin, cos) pairs. "
              "The geometry is a 6 x 6 binary pattern. All training data come from the existing dataset in dataset/. No new "
              "large dataset was generated."),
        ("p", "A leak-free split of the stored dataset was used to retrain the forward model (results/forward_v0_seed20261202). "
              "The single-network test RMSE is 0.2049. The value 0.1758 reported in an earlier draft was not reproduced on this split."),
        ("h2", "Pipelines compared"),
        ("p", "B0: a one-shot inverse network followed by thresholding at 0.5 and evaluation with one frozen forward network. "
              "B1: B0 followed by 180 random single-bit flips scored by the surrogate. "
              "B2: the SCID pipeline with variance-weighted cycle consistency (VWCC) and soft-to-hard annealing (SHA), without the uncertainty-guided "
              "refinement (UGR). B3: B2 followed by UGR, a steepest-descent bit search with 180 surrogate evaluations whose "
              "score is ensemble RMSE plus 1.0 times the mean ensemble standard deviation. The forward surrogate is a five-member ensemble."),
        ("h2", "Independent electromagnetic evaluation"),
        ("p", "Each designed geometry was simulated with Lumerical FDTD using the reduced template of the repository (two solves per pattern, "
              "grid-8 mesh override). The simulated response was converted to the 60-element encoding with a post-processing rule "
              "(experiments/postproc_rule.json) that was fixed once from a pilot of 8 rows, before any comparison between methods. "
              "The primary metric is the unweighted RMSE between this encoding and the target encoding. Targets were frozen before any "
              "comparative run: 12 feasible targets (rows of the dataset) and 12 random phase fields (seed 20261204). "
              "Differences between methods are reported as paired differences with a bootstrap 95% confidence interval (10,000 resamples)."),
        ("p", "Important limitation: the stored dataset labels are not reproduced by the repository FDTD file. On the pilot, the mean absolute error "
              "between the repository FDTD encoding and the stored label was 0.4339, larger than the surrogate error against the label (0.1806). "
              "The independent evaluation is therefore a comparison against a reduced-model FDTD response, not against the process that generated the labels."),
        ("h2", "Multiplexed supercell demonstration"),
        ("p", "A 4 x 4 periodic supercell (period 1.92 micrometres) was designed with a masked loss on 8 of the 60 outputs. At 670 nm the xx and yy "
              "channels carry opposite phase gradients along one axis (target diffraction orders (+1,0) and (-1,0)). At 800 nm they carry opposite phase gradients "
              "along the other axis (orders (0,+1) and (0,-1)). The assignment was fixed before the supercell simulations. The gate is that the desired order has at least "
              "1% efficiency and is the strongest co-polarized order. The sign convention between the encoded phase and the solver is not verified; "
              "the analysis script reports mirrored orders separately."),
        ("h2", "Statistics, budget and reproducibility"),
        ("p", "New training was limited to 12 GPU-hours and EM solves to 24 cumulative solver hours (ledger: results/fdtd_ledger.csv). "
              "Unit tests for encoding order, phase-sign handling, wavelength indexing and cache-key sensitivity are in tests/. "
              "No git repository is present, so a content hash of the code tree and the dependency versions are recorded in reports/environment.md."),
    ]


def theory():
    return [
        ("h1", "Why forward-model error matters for inverse design"),
        ("p", "Let f be the true electromagnetic map from geometry to response and f-hat the learned surrogate. For a design s* and target y, "
              "the triangle inequality gives ||f(s*) - y|| <= ||f-hat(s*) - y|| + ||f(s*) - f-hat(s*)||. The first term is visible to the optimizer. "
              "The second term is the surrogate error at the selected geometry, and optimizing the first term tends to select geometries where the surrogate is over-optimistic. "
              "This is a bound on the physical error of one design. It is not a lower bound on what any design can reach, and the "
              "statement in an earlier draft that the forward error is an irreducible lower bound is withdrawn."),
        ("p", "A Lipschitz argument for the rounding step from relaxed to binary patterns is motivating only; the Lipschitz constant was not measured. "
              "No reciprocity-based limit on the Jones matrix is claimed, because a complete Jones matrix was not computed."),
    ]


def ablation_text():
    return [
        ("h2", "Surrogate-side ablation"),
        ("p", "Components were compared with three seeds each (results/phaseC_ablation.json). The metric is RMSE against an independent forward network, "
              "so these numbers are surrogate-side and do not substitute for the EM evaluation. The ensemble lowers the error (feasible 0.2640 to 0.2124; "
              "design 0.4374 to 0.4113). VWCC alone (0.2268 / 0.4144) does not improve on the ensemble. SHA alone gives 0.2076 / 0.4079, a weak gain. "
              "The combination VWCC+SHA gives 0.2296 / 0.4447. In the discrete search, random flips scored with the UGR objective (0.1856 / 0.4402) and "
              "steepest descent on RMSE only (0.1828 / 0.4378) perform as well as UGR with lambda = 1 (0.1848 / 0.4471). "
              "These data do not support attributing a benefit to VWCC or UGR."),
    ]
