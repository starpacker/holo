# SCID study: framework, code map and reproduction guide

This file describes the code, data flow and artifact layout of the SCID (Self-Consistent Inverse Design) study. It contains no result numbers. Results are in `results/` and `reports/final_report.md`.

## 1. Scope

Computational study only. The plan is `paper/SCID_ACS_Photonics_Execution_Plan.md`. Existing data, checkpoints and solvers are reused. Raw data and original checkpoints are never overwritten. New work lives in `experiments/`, `results/`, `reports/`, `figures/`, `submission/`.

## 2. Environment

- Python 3.8.19 in conda env `mappo`: `C:\ProgramData\anaconda3\envs\mappo\python.exe`
- numpy 1.24.3, scipy 1.10.1, matplotlib 3.7.5, torch 2.4.0
- `python-docx` and `reportlab` are loaded from `c:\holo\.pydeps` (set `PYTHONPATH=c:\holo\.pydeps`)
- Solver: Lumerical FDTD, project `fdtd/Double-sided.fsp` with template `fdtd/Double-sided_template.lsf`
- git is not installed. A code content hash is recorded in `reports/environment.md` by `experiments/record_environment.py`.

## 3. Pipelines compared

| Name | Description |
|---|---|
| B0 | Conventional inverse network (one frozen forward net f0), geometry thresholded at 0.5 |
| B1 | B0 plus 180 random single-bit flips (equal-budget search control) |
| B2 | SCID with VWCC and SHA, no UGR |
| B3 | B2 plus UGR (steepest descent, 180 evaluations, ensemble RMSE + 1.0 x mean ensemble std) |

## 4. Data flow

1. `experiments/phaseA_*.py`: audit of dataset schema, duplicates, encoding, and the match between dataset labels and the repository FDTD project.
2. `experiments/phaseA_forward_baseline.py`, `phaseC_ensemble.py`: forward network and 5-member ensemble on a rotation-grouped split (seed 20261202). Outputs in `results/forward_v0_seed20261202/`, `results/forward_ens/`.
3. `experiments/freeze_protocol.py`, `protocol.yaml`, `targets_frozen.json/.npz`: protocol and targets frozen before any comparison. Feasible targets are dataset rows; design targets are random phase fields (seed 20261204).
4. `experiments/phaseB_inverse_methods.py`, `make_design_patterns.py`, `split_patterns.py`: produce the B0-B3 geometries (`design_patterns.json`, stage 1 = `design_patterns_s1.json`, stage 2 = `design_patterns_s2.json`).
5. `experiments/fdtd_batch.py`: runs each geometry in FDTD (`--reduced --grid8`). Results are cached in `results/fdtd_cache/<key>/` and logged in `results/fdtd_ledger.csv`. Key = sha1(bits + config json)[:16].
6. `experiments/fdtd_encode.py`: converts an FDTD result to the 60-vector (3 wavelengths x 10 polarization angles x sin/cos).
7. `experiments/phaseB_evaluate.py CONFIG N`: RMSE against targets, paired bootstrap (10,000 resamples, seed 20261220), wins/losses. Writes `results/phaseB_eval_<CONFIG>.json/.txt`.
8. `experiments/phaseC_ablation.py`: surrogate-side ablation (3 seeds). Writes `results/phaseC_ablation.json/.txt`.
9. `experiments/phaseE_make_devices.py`, `phaseE_supercell.py`: 4x4 periodic supercell device with four channels, FDTD run and diffraction-order analysis. Writes `results/phaseE/<NAME>/efficiency.json/.txt`.
10. `experiments/post_batch_s1.py`, `post_chain_phaseE_b3.py`, `post_chain_phaseE_rest.py`: unattended chain that evaluates stage 1 and runs the supercells (with a cumulative EM-hour guard of 20 h).
11. `figures/make_figures.py`: regenerates figures from result artifacts.
12. `experiments/make_manifest.py`: writes `results/manifest.csv` with hashes of artifacts.
13. `submission/build_documents.py`: builds manuscript, SI and cover letter (docx and pdf) from `reports/` text and result artifacts.

## 5. Phase E device definition

4x4 supercell, D = 1.92 um. Channels: 670 nm xx to order (+1,0); 670 nm yy to (-1,0); 800 nm xx to (0,+1); 800 nm yy to (0,-1). Only 8 of 60 output entries are constrained (masked loss). The phase-sign convention of the solver is not verified, so the analysis reports the strongest co-polarized order. Gate: efficiency into the desired order is at least 1% and that order is the strongest co-pol order.

## 6. Budget accounting

`results/fdtd_ledger.csv` records wall time and EM job hours per run. Caps: 24 EM job hours, 12 GPU hours, about 96 unique new geometries. `reports/budget.md` holds the plan.

## 7. Reproduction commands

Run from `c:\holo` with the mappo python:

```
python experiments\fdtd_batch.py experiments\design_patterns_s1.json b2_designs --reduced --grid8
python experiments\phaseB_evaluate.py b2_designs 6
python experiments\phaseC_ablation.py
python experiments\phaseE_supercell.py run results\phaseE_devices\DEVICE_B3.json B3
python experiments\phaseE_supercell.py analyse B3
python figures\make_figures.py
python experiments\make_manifest.py
python experiments\record_environment.py
python tests\test_encode_and_cache.py
```

FDTD runs need a Lumerical license and take about 230 s per geometry.

## 8. Known limitations of the pipeline

- The repository FDTD project does not reproduce the stored dataset labels (see `reports/audit.md`, `results/phaseB_grid8_pilot.txt`). Evaluation therefore uses FDTD-derived responses of the designed geometry compared against the targets, and the label mismatch is a stated limitation.
- The reduced template and 8-point grid trade accuracy for run time (see `reports/fsp_settings.md`).
- RCWA is not installed and was not used.
- Holography results of the earlier manuscript are LPA-based, not full-wave (see `reports/phaseF_provenance.md`).

## Phase E execution notes (added after the runs)

- experiments/phaseE_supercell.py run: one FDTD session per device, x-polarised then y-polarised incidence, each about 4 h (104,900 iterations). The subprocess timeout of 6 h covers both polarisations, so a device run is cut off after pol0.mat. To evaluate the y-polarised channels, raise the timeout to at least 9 h or run the two polarisations as separate sessions.
- experiments/phaseE_supercell.py analyse NAME: reads pol0.mat and pol90.mat as MATLAB v7.3 (HDF5) files through h5py and evaluates only the channels whose file exists.
- experiments/tmp_backfill_ledger.py and experiments/tmp_watch_b1.py are one-off scripts that write the Phase E ledger rows for runs whose wrapper was killed before it could write a row.
- B2 supercell was not run (budget).

