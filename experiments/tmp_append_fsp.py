txt = """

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
"""
open(r"c:\holo\reports\fsp_settings.md", "a", encoding="utf-8").write(txt)
print("ok")
