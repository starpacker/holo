# SCID Budget (updated after reduced-template check)

Caps from the execution plan: 12 GPU-hours of new training, 24 cumulative EM solver job-hours, at most about 96 unique new geometries, one 4x4 periodic supercell for the device demo.

## Measured solver cost
- The unmodified template (`fdtd/Double-sided_template.lsf`) calls `run` four times per pattern (polarization 0 and 90 deg, forward and backward incidence). One pattern takes about 10 min (engine restarts observed at 2.3-2.5 min intervals).
- The dataset response uses only columns 1-8 of the output (forward incidence, front and back monitors). A reduced template with 2 runs per pattern (`experiments/fdtd_batch.py --reduced`) reproduces columns 1-8 of the full template exactly (RMS difference 0, `results/phaseB_reduced_vs_full.txt`). Columns 9-16 are zero in the reduced output.
- Measured reduced-template cost: 231.5 s = 0.0643 job-hours per pattern (row 0, batch runner, config `reduced_check`).
- At 0.0643 h per pattern, 24 h would allow about 370 patterns. The 96-geometry cap is the binding limit, not time.
- Cost of a finer mesh is not measured yet. Planning assumption: 3x.

## EM allocation (job-hours, 0.0643 h per pattern at the reference setting)
| Item | Patterns | Hours |
|---|---|---|
| B1 pilot: 8 patterns at the reference setting (row 0 already run) | 7 new | 0.45 |
| B1 convergence: 3 patterns at one finer setting (assume 3x cost) | 3 | 0.6 |
| B2 unit test: 24 targets, up to 3 unique designs per target (B1, B2, B3 plus dedup; B0 included) | at most 72 | 4.6 |
| Device demo: one 4x4 supercell, 2-4 channels (25-35% of the cap) | | 6.0-8.0 |
| Contingency and convergence re-runs (about 15%) | | 3.6 |
| Total | | about 15-17 |

The plan limits are met with this allocation. The headroom is kept for a corrective pass after Gate B and for the supercell cost, which is unknown until a first device simulation is timed. If B2 plus the device would exceed 24 h, the B2 target count is cut toward the plan's minimum (6 feasible + 6 design) before any result is seen, and the cut is written into `experiments/protocol.yaml`.

If the EM budget cannot support the minimum 6+6 targets plus the device, the final status will be BLOCKED (budget), not a reduced claim presented as full.

## GPU
Not yet used by this project. NVIDIA T400 4 GB. 12 GPU-hours are reserved for the forward ensemble (5 members) and the inverse networks. Spent so far: 0.0 h.

## Ledger (append only; the machine-readable per-job ledger is `results/fdtd_ledger.csv`)
| Date | Item | EM job-hours | GPU-hours |
|---|---|---|---|
| 2026-12-02 | B1 pilot run0 (dataset row 0, full template, 4 runs, finished 20:10:08) | about 0.17 (estimated from engine restart times; `pilot_log.txt` was not written because the wrapper process was lost) | 0 |
| 2026-12-02 | Reduced-template check, row 0 (`reduced_check`, 2 runs) | 0.0643 | 0 |
| | Cumulative | about 0.23 | 0 |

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

## Phase E actual cost (added 2026-12-03)

Each 4x4 supercell run has 104,900 FDTD iterations and about 4 h of wall time per polarisation (130 Mnodes/s on one process). The wrapper in experiments/phaseE_supercell.py used a 6 h timeout for both polarisations together, so the B3 and B0 runs were killed after the x-polarised run had written pol0.mat and before the y-polarised run finished. Their ledger rows were backfilled by experiments/tmp_backfill_ledger.py (B3 7.71 h, B0 7.90 h, ok=False). B1 was stopped after pol0.mat completed (experiments/tmp_watch_b1.py). B2 was not run because a further 8 h would exceed the 24 EM-hour cap (cumulative 19.77 h before B1). Only the x-polarised channels (670 nm xx to (+1,0) and 800 nm xx to (0,+1)) were evaluated; the two y-polarised channels were not evaluated for any device.


B1 supercell: x-polarised run finished at 2026-12-03 20:03 and the solver was stopped before the y-polarised run (3.84 h wall). Cumulative EM hours after B1: 23.62 of 24.


## Budget decision (2026-12-04)

The user approved continuing past the 24 EM-hour cap (cumulative 23.62 h) to run Phase B stage 2 (48 patterns, about 3.1 h), then Phase E y-polarised channels and a simplified-method test, in that order (B, C, D, E). Every extra run is logged in results/fdtd_ledger.csv.

