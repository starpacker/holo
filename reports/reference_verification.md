# Reference verification (working draft)

Status: NOT VERIFIED ONLINE. This workflow had no web access. Every entry below was read from `reports/refs_extracted.txt` (extracted from `paper/SCID.docx` by `experiments/extract_refs.py`). Plausibility remarks come from memory and are marked UNVERIFIED. The authors must check each entry against the publisher record.

## Structural issues found in the list (VERIFIED from the extracted text)
- The list order is 1, 2, 3, 11, 5, 6, 7, 8, 9, 10. Entry [11] sits where [4] should be.
- Entry [11] has no authors and no venue: "Transfer Learning with Gradient-based Optimization Enhances Multifunctional Holography. (2025)". It cannot be checked from the list.
- No entry numbered [4] exists. Whether the in-text citation [4] and the entry [11] refer to the same work was not checked.
- The in-text citation numbers in the manuscript were not compared with this list (UNVERIFIED).
- "&amp;" in the extracted text is an XML escape artifact, not a manuscript error.

## Per-entry status
| # | Entry (short) | Status |
|---|---|---|
| 1 | Chen & Capasso, Nat. Rev. Mater. 6, 381-399 (2021) | from the list; not verified online |
| 2 | Maguid et al., ACS Photonics 4, 2462-2471 (2017) | from the list; not verified online |
| 3 | Liu et al., Nanophotonics 8, 1271-1279 (2019) | from the list; not verified online |
| 4/11 | Transfer learning ... multifunctional holography (2025) | incomplete (no authors, no venue); authors must complete |
| 5 | Jiang & Fan, Nano Lett. 19, 5366-5372 (2019) | from the list; not verified online |
| 6 | Zhu et al., ICCV 2223-2232 (2017) | from the list; not verified online |
| 7 | Lakshminarayanan et al., NeurIPS 30 (2017) | from the list; not verified online |
| 8 | Kendall & Gal, NeurIPS 30 (2017) | from the list; not verified online |
| 9 | Hinton et al., arXiv:1503.02531 (2015) | from the list; not verified online |
| 10 | Lu et al., DeepONet, J. Comp. Phys. 430, 110081 (2021) | possible venue mismatch: my recollection is that DeepONet appeared in Nature Machine Intelligence (2021). UNVERIFIED; authors must check |

## Required author action
1. Verify every entry (authors, title, venue, volume, pages, year, DOI) against the publisher or arXiv record.
2. Complete entry [11] and fix the numbering.
3. Compare in-text citation numbers with the final list.
4. Check whether work that the SCID method builds on (tandem networks, ensemble and uncertainty methods, discrete or binary optimization of metasurfaces) is cited adequately. No literature search was done here.
