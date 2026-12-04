# Author review required before any submission

This package was prepared by an AI assistant. It has not been submitted anywhere. Nothing here names authors, affiliations, funding or competing interests. The responsible authors must supply and check the items below.

## Items only the authors can provide
- Author list, affiliations, ORCID iDs, corresponding author, author contributions.
- Funding statement, acknowledgements, competing-interest statement.
- Confirmation that all authors approve the final scope of claims.
- Confirmation of the data and code availability statement (which files may be released, licence).
- Permission to reuse any figure from earlier versions of the manuscript.

## Scientific points the authors must decide
- The stored labels in `dataset/opr_*.txt` were not reproduced by `fdtd/Double-sided.fsp` with the repository template under any of the 288 tested post-processing rules (reports/audit.md, items 10-12 and 18). The authors need to locate the original label-generation script and solver settings, or accept that the FDTD-derived metric in this study is a separate physical reference.
- The old figures (0.1758, 0.2908, 0.2528, 0.1734, 0.1482, 0.162) were not reproduced on a leakage-free split (audit items 9 and 15). Decide whether to drop or re-derive them.
- VWCC, SHA and UGR individually did not beat simpler baselines on the surrogate-side ablation (audit item 17). The manuscript scope must follow the evidence in reports/final_report.md, not the earlier claims.
- Holography results (12/30/40 channels) have unverified provenance and are labelled as not full-wave (reports/phaseF_provenance.md).

## Not done on purpose
- No journal submission, no author invention, no 200x200 full-device FDTD, no fabrication.
