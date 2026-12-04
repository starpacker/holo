# Phase F: holography provenance (working note)

Status: file inventory only. No holography code was read in full and no holography experiment was run. No EM evidence exists for any holography claim.

## Observed (file listing and keyword search only)
- `whole.py` and `VDNN_phase_array.py` define `loss_ensemble(pred, target, epoch, num_epochs)` and write `VDNN_phase_array/tensor_output_*.txt` and `loss.txt` and per-epoch PNGs.
- `4/VDNN_phase_array/` and `4/best/` hold `tensor_output_*.txt` (about 11 MB each), `loss.txt`, `best_now.png`, `origin.png`, `zero_start.png`, and `4/best/VDNN_best.py`.
- `pictures/` holds 87 target images (capital letters, lowercase letters, numbers, zodiac signs).

## UNVERIFIED (must be read from code before any claim)
- How the optimised phase array is converted to meta-atom geometries (forward-model-based, lookup-table, or other).
- Which saved tensor file and which script/seed produced each manuscript holography figure (12/30/40-channel).
- Whether `loss_ensemble` has any relation to the manuscript's forward-model ensemble. Its name suggests a holography loss schedule over epochs, but this was not read.

## Rule for the manuscript
- Until the points above are checked, holography results are labelled `provenance unverified, not full-wave` and no sentence may present them as FDTD-verified.
- Phase B and Phase E results are the only independent EM evidence in this study.

## Not done
- No re-run, no seed or hyperparameter audit, no figure-to-file mapping. These items stay `needs new evidence`.
