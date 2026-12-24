WeedsGalore E11 - Seven-arm T4 benchmark
=========================================

Scope
-----
Computational complexity, inference latency, GPU memory,
measurement stability and task-specific Pareto analysis.

Measurement protocol
--------------------
Tesla T4, PyTorch eager, FP32, batch size 1.
Input shape: 1 x 5 x 600 x 600.
No test-time augmentation.
TF32 disabled for both matmul and cuDNN.
30 warm-up and 100 timed forwards per model per round.
Three rounds and 300 timed forwards per model.

Timing covers device-resident input to device-resident logits.
Data loading, preprocessing and postprocessing are excluded.

Quality evaluation
------------------
Date-macro quality estimates use four held-out acquisition
dates and five seeds.

Timing uses one verified checkpoint per model from the
25 May 2023 fold and seed 0.

Reporting conventions
---------------------
FPS = 1000 / mean latency in milliseconds.
Latency is summarized by median and p95.
Memory is reported as peak PyTorch allocated and reserved MiB.
One multiply-accumulate corresponds to two FLOPs.

Counted GFLOPs exclude arithmetic operations unsupported
by the profiler. See the operator audit for details.

Limitations
-----------
Latency increased over the measurement rounds.
Small speed differences must be interpreted cautiously.
Pareto membership is based on observed point estimates.
Temperature associations do not establish causality.
Jetson measurements are unavailable.

Reproduction dependencies
-------------------------
The archive contains benchmark evidence and available scripts.
The original repository and verified E1 checkpoints are
required for full inference reproduction.
Checkpoint weights are excluded from this evidence archive.

Notebook source cells recovered from session history are
supplementary and are not independently authenticated as the
exact source executed for each historical output.

All raw timing samples are retained.
