# From the course project to the audit

The original AI ethics project asked how uneven representation by age and recorded gender affects the interpretation of a stroke classifier. It started by counting people in each group. Those counts provide an immediate check on a modeling decision: where does a person aged exactly 40 belong?

| Age in the source data | Records | Recorded strokes |
| --- | ---: | ---: |
| Under 40 | 2,170 | 8 |
| Exactly 40 | 74 | 0 |
| Over 40 | 2,866 | 241 |
| **Total** | **5,110** | **249** |

The original comparison used “under 40” and “over 40,” which left 74 records outside the comparison. The public audit assigns those records to the 40-and-older group. The age cutoff preserves the research question from the course project. It has no clinical interpretation here.

The course report considered a derived lifespan-risk label and explored reweighing. This version evaluates the recorded stroke label alone. It compares predictions against observed labels on a fresh, fixed holdout. Class weighting gives more influence to the rare stroke label during model fitting. It does not directly optimize parity across age or gender groups.

## Reading the results

Sensitivity asks, “Of the records labeled stroke, how many did the model identify?” The false-positive rate asks, “Of the records without that label, how many did the model flag?” Reporting both matters because increasing the number of positive predictions can recover missed cases while also creating more false alarms.

The under-40 group accounts for 2,170 records but only eight positives in the full dataset. Looking only at the group size gives a misleading sense of how precisely its sensitivity can be measured. The published results include the positive and negative counts so a reader can reconstruct every reported rate.

A follow-up study could repeat the evaluation across splits and examine the range of subgroup estimates. Evaluating on independently collected data would address a different question: whether the pattern transfers beyond this dataset.
