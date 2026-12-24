WeedsGalore object evaluation

This archive contains seven-arm object metrics from
140 checkpoint sets, four held-out dates and five seeds.

Primary matching threshold: IoU >= 0.50.
Sensitivity threshold: IoU >= 0.25.

Predicted objects use 8-connected components.
No minimum area filtering is applied.

GT size groups:
Small: <=45 pixels.
Medium: 46-147 pixels.
Large: >=148 pixels.

TP and FN are grouped by ground-truth area.
FP is grouped by predicted component area.

Mean matched IoU uses matched objects only.
Mean IoU over all GT assigns zero to missed GT objects.

Count MAE is averaged over the 156 test images.
Count bias is predicted count minus GT count.

The archive includes 60 new prediction archives.
The previous 80 prediction archives remain in the
official E7 archive.

Four image-level confusion discrepancies relative to
the historical semantic evaluation were retained and
documented. Repeated predictions were stable.
A common-exclusion analysis was performed on 152 images.

The bootstrap intervals reflect seed variability
conditional on four observed acquisition dates.
They do not quantify generalization to new farms.
Pairwise comparisons are exploratory and unadjusted
for multiple comparisons.

Model checkpoints are stored separately.