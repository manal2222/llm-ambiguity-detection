# Dataset sizes

Dataset sizes across processing stages, final class distributions, and split sizes.
The scripts in this folder reproduce every number (see "Rebuild the datasets" in the main README).

| Processing stage | CA | PAA | ReqEval | DAMIR | QuRE |
|---|---|---|---|---|---|
| Original size (annotated units) | 1,284 segments | 1,254 segments | 212 pronouns | 930 rows | 2,187 occurrences |
| Requirement-level size | 975 | 1,144 | 200 | 110 | 2,111 |
| After duplicate removal | 974 | 1,142 | 200 | 110 | 2,109 |
| Excluded (overlap / filter) | 214 | 214 | – | – | 1,116 |
| **Final number of requirements** | **760** | **928** | **200** | **110** | **993** |
| Ambiguous | 463 (60.9%) | 474 (51.1%) | 106 (53.0%) | 42 (38.2%) | 321 (32.3%) |
| Unambiguous | 297 (39.1%) | 454 (48.9%) | 94 (47.0%) | 68 (61.8%) | 672 (67.7%) |
| Development set size | 608 | 742 | 130ᵃ | 88 | 794 |
| Test set size | 152 | 186 | 70ᵃ | 22 | 199 |

ᵃ ReqEval retains its original training/test split.

CA, PAA, DAMIR, and QuRE were split 80/20 using random sampling stratified by label (seed 42).
The requirement IDs of each split are in `data/splits/`.
