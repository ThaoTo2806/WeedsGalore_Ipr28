WeedsGalore statistical analysis and publication evidence

Scope
Seven refinement configurations.
Four held-out acquisition dates.
Five training seeds.
140 checkpoint sets.
156 unique images and 5460 image evaluations.
10029 annotated weed instances.

Source evidence
Official E1 semantic confusion matrices.
E7 and E9 object-level evaluations.
Four documented E9 replay discrepancies were retained.

Primary aggregation
Equal weighting of the four acquisition dates.

Secondary aggregation
Semantic metrics use pooled confusion matrices.
Count and cover errors assign equal weight to images.

Agricultural metrics
Weed-cover MAE is measured in percentage points.
Count MAE is measured in plants per image.
Positive count bias indicates overcounting.

Statistical analysis
Paired percentile bootstrap across five matched seeds.
All 3125 ordered bootstrap resamples were enumerated.

The intervals describe seed variability conditional on
the four observed acquisition dates.
Comparisons are exploratory and unadjusted for multiplicity.

Sensitivity analyses
Alternative aggregation methods.
Common exclusion of four affected images where applicable.
Post-hoc omission of individual acquisition dates.
No models were retrained for the date omission analysis.

Correlation analysis
Model-level correlations use seven configurations.
Image-level analyses average five seeds first.
Associations are descriptive and do not establish causality.

Publication materials
Six figures in PNG, PDF and SVG formats.
Eight CSV tables and figure captions.

Model checkpoints and original prediction masks are
maintained separately in the preceding experiments.

The archive contains a SHA-256 manifest covering all
members except the manifest itself.