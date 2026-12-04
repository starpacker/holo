# Settings read from fdtd/Double-sided.fsp (headless probe, VERIFIED)

Source: results/geom_probe/probe7.lsf -> probe7_out.txt (run on a copy, probe.fsp; fdtd/ was not modified).

| Object | Property | Value |
|---|---|---|
| FDTD | x, y centre | 0, 0 |
| FDTD | x span, y span | 480 nm, 480 nm (one unit cell) |
| FDTD | z min, z max | -500 nm, 700 nm |
| FDTD | mesh accuracy | 4 |
| FDTD | simulation time | 1 ps |
| source | x span, y span in .fsp | 960 nm (the template overrides to 500 nm) |
| source | z in .fsp | -500 nm (the template sets 260 nm, direction Backward) |
| source | wavelength range | 530 nm to 1550 nm |
| front_monitor | z, x span, y span | 300 nm, 480 nm, 480 nm |
| back_monitor | z, x span, y span | -500 nm, 480 nm, 480 nm |
| front_monitor | frequency points | 103; global monitor settings not overridden |

Not read (string properties failed in the probe because num2str was applied to a string): boundary conditions, source injection axis, monitor type. Phase E sets periodic boundaries explicitly in its own script and checks the result with a zero-order sanity test.

Consequences:
- The unit cell is 480 nm and the monitors span one period, so the integrated monitor field in the template is the zero-order complex amplitude (area-integral of a periodic field), in the .fsp's own normalisation. It is not an absolute efficiency. Absolute efficiency needs a source-power normalisation (Phase E).
- The z-extent is 1.2 um and the front monitor sits 270 nm above the 30 nm pattern layer, so higher diffraction orders (evanescent for a 480 nm period at 530 to 800 nm? not assumed here) are not separately resolved by this monitor. A 1.92 um supercell supports propagating orders, so Phase E needs a far-field projection or a grating-order decomposition of the field at a plane.


## Addendum: geometry, boundaries, source (VERIFIED, results/geom_probe/probe8.lsf -> probe8_out.txt)

| Object | Value |
|---|---|
| FDTD boundaries | x: Periodic, y: Periodic, z min: PML, z max: PML |
| source | PlaneSource, injection axis z-axis, direction Forward in the .fsp (the template sets Backward at z = 260 nm) |
| front_monitor, back_monitor | DFTMonitor (point/plane, z span 0) |
| Au_substrate | Rectangle 500x500 nm, z centre -150 nm, thickness 100 nm, Au (Palik) |
| SiO2 | Rectangle 500x500 nm, z centre -50 nm, thickness 100 nm, SiO2 (Palik) |
| Si | Rectangle 500x500 nm, z centre -375 nm, thickness 350 nm, Si (Palik) |
| rectangle0..63 | 60x60 nm, z 0 to 30 nm, material Au (Palik) |
| mesh override region | 480x480 nm, z centre 15 nm, z span 42 nm |

Interpretation (INFERENCE from the numbers above, not a separate measurement): the template puts the source at z = 260 nm travelling in -z, and front_monitor sits at z = 300 nm, behind the source plane. A plane source injects in one direction only, so front_monitor records the field returned upward from the structure (reflection). The structure is a gold rectangle layer on a 100 nm SiO2 spacer over a 100 nm gold mirror, so the unit cell is a reflective gap-plasmon cell and the "transmission" language in the old text should be checked against this (record in manuscript audit). Phase E consequences:
- the supercell device is a reflective one; efficiency is the reflected power in a chosen diffraction order divided by the incident source power;
- orders can be read from the monitor plane at z = 300 nm by a 2D Fourier decomposition of the complex field (plane-wave expansion), which needs the monitor to cover the whole 1.92 um supercell;
- the periodic x and y boundaries are already set in the .fsp, so only the region and source spans change.
