WeedsGalore E12 - Component Area Sensitivity
=====================================================

Purpose
-------
Assess the sensitivity of object detection and weed-count
estimation to predicted connected-component area filtering.

Experimental design
-------------------
Seven model configurations.
Four held-out acquisition dates.
Five training seeds.
156 unique images and 10,029 annotated weed objects.
140 verified checkpoint prediction sets.
5,460 original model-image evaluations.

Area thresholds
---------------
0 pixels: unfiltered primary evaluation.
3 pixels: retain components with area >= 3.
5 pixels: retain components with area >= 5.
10 pixels: retain components with area >= 10.

Predicted weed components are extracted with 8-connectivity
inside valid regions. Ground-truth objects remain unchanged.

Matching
--------
Official E7 greedy one-to-one matching.
IoU thresholds of 0.50 and 0.25.
Object geometry is computed from the original prediction.
Whole components below each threshold are removed.
Matching is repeated separately at each threshold.

Reproduction
------------
The unfiltered evaluation reproduced E9 object metrics
within the declared numerical tolerance.
The optimized component filtering implementation was checked
against direct filtering in 840 image-threshold comparisons.

Statistics
----------
Date-macro and pooled aggregation.
95% paired-seed percentile bootstrap intervals.
All 3,125 ordered bootstrap samples of five seeds.
Acquisition dates are treated as fixed.
Intervals are exploratory and unadjusted for multiplicity.

Historical replay
-----------------
Four previously documented discrepancies were retained.
A secondary analysis excludes the same four image IDs across
all arms and seeds, leaving 152 images and 9,695 GT objects.

Interpretation
--------------
The unfiltered results remain the primary evaluation.
Thresholds are sensitivity settings.
No deployment threshold was selected using held-out results.

Reproducibility
---------------
Original prediction masks, checkpoint weights and GT image
caches are excluded from this evidence archive.
Their manifests and checksums are retained where applicable.
Full reruns require the original dataset, masks and repository.

Paths stored inside original reports reflect the Kaggle
environment used during execution.

Notebook source cells recovered from session history are
supplementary and are not independently authenticated.

The external SHA-256 file verifies the original ZIP.
The embedded manifest verifies its payload files.
