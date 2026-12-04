## Surrogate-side ablation (Phase C)

The ablation used 12 feasible and 12 design targets and 3 seeds. The metric is the RMSE between the target encoding and the prediction of an independent forward network, so it measures surrogate-side cycle error only and is not an electromagnetic result. Source: results/phaseC_ablation.txt, produced by experiments/phaseC_ablation.py.

Feasible and design RMSE by variant: plain network (A) 0.2640 and 0.4374; ensemble (E) 0.2124 and 0.4113; VWCC (V) 0.2268 and 0.4144; SHA (S) 0.2076 and 0.4079; VWCC with SHA (VS) 0.2296 and 0.4447.

Starting from VS, discrete search gave these feasible and design RMSE values: random single-bit flips with the UGR objective 0.1856 and 0.4402; steepest descent on RMSE only 0.1828 and 0.4378; steepest descent with UGR at lambda 1 0.1848 and 0.4471. The start point was 0.2296 and 0.4762.

The ensemble lowers the cycle error relative to the plain network. VWCC does not improve on the ensemble, and SHA gives at most a small gain. Discrete local search lowers the error from the start point, but UGR does not beat random flips or RMSE-only steepest descent. The ablation therefore does not support claims that VWCC or UGR contribute to the gain.
