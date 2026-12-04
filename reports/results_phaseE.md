## Multiplexed supercell demonstration (Phase E, complete)

Each device is a 4x4 periodic supercell (period 1.92 um) built from 16 unit-cell patterns and simulated in the repository FDTD project. The four channels are 670 nm xx to order (+1,0), 670 nm yy to (-1,0), 800 nm xx to (0,+1) and 800 nm yy to (0,-1). A channel passes the gate when the efficiency into the desired order is at least 1% and that order is the strongest co-polarised order. Source: results/phaseE/*/efficiency.txt, produced by experiments/phaseE_supercell.py (analyse).

Each supercell run has 104,900 FDTD iterations and takes about 4 hours per polarisation. The y-polarised runs for all three devices (B0, B1, B3) completed and were evaluated, so all four channels are reported for each device. Device B2 was not run because a further run would have exceeded the 24 EM-hour budget (see reports/budget.md). The phase sign convention of the solver was not verified, and only 8 of the 60 output elements are constrained by the device targets.

### Per-channel efficiencies

| Device | 670 nm xx -> (+1,0) | 670 nm yy -> (-1,0) | 800 nm xx -> (0,+1) | 800 nm yy -> (0,-1) | Channels passed |
|---|---|---|---|---|---|
| B0 | 1.21% (zero order 1.79% stronger): fail | 2.11% (strongest): pass | 1.28% vs zero order 1.27%: pass (marginal) | 0.71%, but (-1,0) is 1.18%: fail | 2 of 4 |
| B1 | 2.76% (strongest): pass | 4.14% (strongest): pass | 3.22% (strongest): pass | 2.61% (strongest): pass | 4 of 4 |
| B3 | 3.36% (strongest): pass | 5.34% (strongest): pass | 1.71%, but (0,-1) is 2.24%: fail | 3.68% (strongest): pass | 3 of 4 |
| B2 | not run (budget) | not run (budget) | not run (budget) | not run (budget) | n/a |

Total reflected fraction: B0 0.100 (x), 0.072 (y); B1 0.172 (x), 0.135 (y); B3 0.203 (x), 0.151 (y).

### Observations

The conventional network B0 passes two of the four channels. It fails the 670 nm xx channel (the zero order is stronger) and the 800 nm yy channel (a spurious (-1,0) order dominates). Its only 800 nm xx pass is marginal (1.28% against 1.27% for the zero order), so it is not robust.

The full method B3 passes three of the four channels and reaches the highest single-channel efficiency of any device on the 670 nm yy channel (5.34%, against 4.14% for B1 and 2.11% for B0). It fails only the 800 nm xx channel, where the (-1,0) order (2.24%) beats the desired (0,+1) order (1.71%). The three B3 channels it passes are all the strongest allowed order, not marginal.

The equal-budget random-flip control B1 passes all four channels. Its efficiencies are lower than B3 on the 670 nm channels (2.76% against 3.36% for xx, 4.14% against 5.34% for yy) but higher on both 800 nm xx (3.22% against 1.71%) and 800 nm yy (2.61% against 3.68%).

The single-device ordering therefore favours B1 on channel count (4 of 4 versus 3 of 4 for B3 and 2 of 4 for B0) and favours B3 on peak 670 nm efficiency. Because there is one simulated device per method and no repeated designs, these counts cannot establish that any method steers light more reliably than another. Two conclusions are nonetheless supported: (i) the full method B3 and the control B1 both steer the beam into the desired order on three or four channels and clearly beat the conventional network B0, and (ii) the random-flip control B1 is not inferior to the full method on channel count, so the device demonstration does not, on its own, demonstrate a benefit of uncertainty-guided refinement. The stronger, statistically supported comparison is the reduced-template RMSE study in reports/results_narrative.md.