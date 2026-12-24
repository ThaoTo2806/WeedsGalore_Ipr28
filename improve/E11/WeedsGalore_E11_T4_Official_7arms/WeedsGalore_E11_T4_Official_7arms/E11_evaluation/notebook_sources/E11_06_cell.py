# ============================================================
# E11.06 | BENCHMARK VALIDATION AND STABILITY AUDIT
# ============================================================

from pathlib import Path
import hashlib
import json
import time
import itertools

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "E11_evaluation"
T4 = ROOT / "T4"
OUT = ROOT / "validation"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_REPORT_SHA = (
    "5156c614f224b527cf8932bb09ade365e891cdc704f9e1e2283599f8ec0fa091"
)

EXPECTED_PROTOCOL_SHA = (
    "f0fe92a7d266c26e2b629b4ff257fdeccfdffb133843639f1de6140302e907c4"
)

ARMS = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi",
]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )

def compare(a, b, label, tolerance=1e-8):

    error = abs(float(a) - float(b))

    require(
        np.isfinite(error) and error <= tolerance,
        f"{label}: {a} != {b}"
    )

    return error

print("=" * 76)
print("E11.06 | BENCHMARK VALIDATION AND STABILITY AUDIT")
print("=" * 76)

# ============================================================
# 1. Evidence verification
# ============================================================

print("\n[1] EVIDENCE VERIFICATION")

latest = read_json(T4 / "E11_05_latest_PASS.json")

report_path = Path(latest["report"])

require(
    sha(report_path)
    == latest["report_sha256"]
    == EXPECTED_REPORT_SHA,
    "E11.05 report checksum mismatch"
)

report = read_json(report_path)

require(report["status"] == "PASS", "E11.05 not passed")

protocol_path = Path(report["protocol"])

require(
    sha(protocol_path)
    == report["protocol_sha256"]
    == EXPECTED_PROTOCOL_SHA,
    "Protocol checksum mismatch"
)

protocol = read_json(protocol_path)

require(
    sha(protocol["schedule_path"])
    == protocol["schedule_sha256"],
    "Schedule checksum mismatch"
)

require(
    sha(protocol["input_path"])
    == protocol["input_sha256"]
    == report["input_sha256"],
    "Input checksum mismatch"
)

require(
    sha(T4 / "e11_05_timing.py")
    == report["script_sha256"],
    "Timing script checksum mismatch"
)

for key, item in report["outputs"].items():

    require(
        sha(item["path"]) == item["sha256"],
        f"SHA mismatch: {key}"
    )

    print(f"PASS {key:20s}")

complexity_path = ROOT / "complexity/E11_04_PASS.json"

require(
    sha(complexity_path)
    == report["complexity_report_sha256"],
    "Complexity report mismatch"
)

complexity_report = read_json(complexity_path)

for key, item in complexity_report["outputs"].items():

    require(
        sha(item["path"]) == item["sha256"],
        f"Complexity SHA mismatch: {key}"
    )

print("PASS E11.04 complexity evidence")
print("PASS E11.05 timing evidence")

# ============================================================
# 2. Load official timing data
# ============================================================

def load_table(key):
    return pd.read_csv(
        report["outputs"][key]["path"]
    )

timings = load_table("timings")
rounds = load_table("rounds")
summary = load_table("summary")
telemetry = load_table("telemetry")

schedule = pd.read_csv(protocol["schedule_path"])

complexity = pd.read_csv(
    complexity_report["outputs"]["summary"]["path"]
)

operators = pd.read_csv(
    complexity_report["outputs"]["operators"]["path"]
)

print("\n[2] DATA COVERAGE")

require(len(timings) == 2100, "Expected 2100 timings")
require(len(rounds) == 21, "Expected 21 arm-rounds")
require(len(summary) == 7, "Expected 7 models")
require(len(telemetry) == 44, "Expected 44 telemetry records")

require(
    report["total_warmup_forwards"] == 630,
    "Warm-up count mismatch"
)

require(
    set(timings.arm) == set(ARMS),
    "Arm mismatch"
)

require(
    timings.groupby("arm").size().eq(300).all(),
    "Expected 300 samples per arm"
)

require(
    timings.groupby(
        ["arm", "round"]
    ).size().eq(100).all(),
    "Expected 100 samples per arm-round"
)

require(
    not timings.duplicated(
        ["arm", "round", "iteration"]
    ).any(),
    "Duplicate samples"
)

require(
    np.isfinite(timings.latency_ms).all()
    and timings.latency_ms.gt(0).all(),
    "Invalid latency"
)

for (arm, r), g in timings.groupby(["arm", "round"]):

    require(
        sorted(g.iteration.tolist())
        == list(range(1, 101)),
        f"{arm}, round {r}: missing iterations"
    )

require(
    report["precision"] == "FP32"
    and report["batch_size"] == 1
    and report["tta"] == "none",
    "Measurement settings mismatch"
)

require(
    not report["runtime"]["matmul_allow_tf32"]
    and not report["runtime"]["cudnn_allow_tf32"],
    "Effective TF32 setting mismatch"
)

print("PASS 2100 timing samples")
print("PASS 630 reported warm-up forwards")
print("PASS 21 arm-rounds")
print("PASS 300 samples per arm")
print("PASS 44 telemetry records")
print("PASS FP32 | batch 1 | TTA none | TF32 off")

# ============================================================
# 3. Verify measurement order
# ============================================================

print("\n[3] MEASUREMENT ORDER")

schedule = schedule.sort_values(
    ["round", "position"]
).reset_index(drop=True)

actual = rounds.sort_values(
    "sequence"
).reset_index(drop=True)

require(
    len(schedule) == len(actual),
    "Schedule length mismatch"
)

for i in range(len(schedule)):

    a = schedule.iloc[i]
    b = actual.iloc[i]

    require(
        a["arm"] == b["arm"]
        and int(a["round"]) == int(b["round"])
        and int(a["position"]) == int(b["position"])
        and int(b["sequence"]) == i + 1,
        f"Order mismatch at sequence {i+1}"
    )

    g = timings.loc[
        timings.sequence.eq(i + 1)
    ]

    require(
        len(g) == 100
        and g.arm.eq(a["arm"]).all()
        and g["round"].eq(a["round"]).all()
        and g.position.eq(a["position"]).all(),
        f"Sample schedule mismatch at sequence {i+1}"
    )

for r in [1, 2, 3]:

    current = actual.loc[
        actual["round"].eq(r)
    ]

    print(
        f"Round {r}:",
        " -> ".join(current.arm.tolist())
    )

print("PASS locked schedule reproduced")

# ============================================================
# 4. Recompute timing statistics
# ============================================================

print("\n[4] RECOMPUTING TIMING STATISTICS")

checks = []

def recompute(values):

    x = np.asarray(values, dtype=np.float64)

    return {
        "samples": len(x),
        "mean_ms": float(np.mean(x)),
        "median_ms": float(np.median(x)),
        "p95_ms": float(np.percentile(x, 95)),
        "fps": float(1000.0 * len(x) / np.sum(x)),
        "sd_ms": float(np.std(x, ddof=1)),
        "min_ms": float(np.min(x)),
        "max_ms": float(np.max(x)),
    }

for arm in ARMS:

    g = timings.loc[timings.arm.eq(arm)]

    expected = summary.loc[
        summary.arm.eq(arm)
    ].iloc[0]

    computed = recompute(g.latency_ms)

    for metric, value in computed.items():

        error = compare(
            value,
            expected[metric],
            f"{arm}: {metric}"
        )

        checks.append({
            "arm": arm,
            "round": 0,
            "metric": metric,
            "computed": value,
            "reported": expected[metric],
            "absolute_error": error,
        })

    arm_rounds = rounds.loc[
        rounds.arm.eq(arm)
    ]

    for metric in [
        "peak_allocated_MiB",
        "peak_reserved_MiB",
        "incremental_peak_MiB",
    ]:

        value = arm_rounds[metric].max()

        error = compare(
            value,
            expected[metric],
            f"{arm}: {metric}"
        )

        checks.append({
            "arm": arm,
            "round": 0,
            "metric": metric,
            "computed": value,
            "reported": expected[metric],
            "absolute_error": error,
        })

    for r in [1, 2, 3]:

        selected = g.loc[g["round"].eq(r)]

        expected_round = arm_rounds.loc[
            arm_rounds["round"].eq(r)
        ].iloc[0]

        values = recompute(selected.latency_ms)

        for metric, value in values.items():

            error = compare(
                value,
                expected_round[metric],
                f"{arm}: round {r}: {metric}"
            )

            checks.append({
                "arm": arm,
                "round": r,
                "metric": metric,
                "computed": value,
                "reported": expected_round[metric],
                "absolute_error": error,
            })

    print(f"PASS {arm:16s} | 300 samples")

checks = pd.DataFrame(checks)

print("Numerical checks:", len(checks))
print(
    "Maximum absolute error:",
    checks.absolute_error.max()
)

# ============================================================
# 5. Round stability
# ============================================================

print("\n" + "=" * 76)
print("[5] ROUND STABILITY")
print("=" * 76)

round_matrix = rounds.pivot(
    index="arm",
    columns="round",
    values="median_ms"
).loc[ARMS]

stability = pd.DataFrame(index=ARMS)

stability.index.name = "arm"

stability["round_1_ms"] = round_matrix[1]
stability["round_2_ms"] = round_matrix[2]
stability["round_3_ms"] = round_matrix[3]

stability["mean_round_median_ms"] = (
    round_matrix.mean(axis=1)
)

stability["round_sd_ms"] = (
    round_matrix.std(axis=1, ddof=1)
)

stability["round_cv_pct"] = (
    100 * stability.round_sd_ms
    / stability.mean_round_median_ms
)

stability["round3_minus_round1_ms"] = (
    round_matrix[3] - round_matrix[1]
)

stability["round3_minus_round1_pct"] = (
    100 * (round_matrix[3] / round_matrix[1] - 1)
)

stability["monotonic_increase"] = (
    (round_matrix[2] > round_matrix[1])
    & (round_matrix[3] > round_matrix[2])
)

stability = stability.reset_index()

print(stability.round(4).to_string(index=False))

print(
    "\nArms with increasing round medians:",
    int(stability.monotonic_increase.sum()),
    "/ 7"
)

# ============================================================
# 6. Within-round paired comparisons
# ============================================================

print("\n" + "=" * 76)
print("[6] PAIRED ROUND CONTRASTS")
print("=" * 76)

indexed = summary.set_index("arm")

pair_rows = []

for arm, ref in itertools.combinations(ARMS, 2):

    for a, b in [(arm, ref), (ref, arm)]:

        delta = (
            round_matrix.loc[a]
            - round_matrix.loc[b]
        ).to_numpy(dtype=float)

        pooled_delta = (
            indexed.loc[a, "median_ms"]
            - indexed.loc[b, "median_ms"]
        )

        pair_rows.append({
            "arm": a,
            "reference": b,
            "round1_delta_ms": delta[0],
            "round2_delta_ms": delta[1],
            "round3_delta_ms": delta[2],
            "mean_round_delta_ms": delta.mean(),
            "median_round_delta_ms": np.median(delta),
            "pooled_median_delta_ms": pooled_delta,
            "min_delta_ms": delta.min(),
            "max_delta_ms": delta.max(),
            "faster_rounds": int((delta < 0).sum()),
            "slower_rounds": int((delta > 0).sum()),
            "consistent_direction": bool(
                (delta < 0).all()
                or (delta > 0).all()
            ),
        })

pairs = pd.DataFrame(pair_rows)

main_pairs = [
    ("raw_msi", "no_llr"),
    ("raw_rgb_nir", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("f1", "raw_msi"),
    ("encoder_h2", "f1"),
]

selected_pairs = pd.concat([
    pairs.loc[
        pairs.arm.eq(a)
        & pairs.reference.eq(b)
    ]
    for a, b in main_pairs
], ignore_index=True)

print(
    selected_pairs[[
        "arm",
        "reference",
        "round1_delta_ms",
        "round2_delta_ms",
        "round3_delta_ms",
        "mean_round_delta_ms",
        "pooled_median_delta_ms",
        "faster_rounds",
        "consistent_direction",
    ]].round(4).to_string(index=False)
)

# ============================================================
# 7. Telemetry and temporal drift
# ============================================================

print("\n" + "=" * 76)
print("[7] GPU TELEMETRY AND TEMPORAL DRIFT")
print("=" * 76)

after = telemetry.loc[
    telemetry.stage.eq("after_timing")
].copy()

before = telemetry.loc[
    telemetry.stage.eq("before_warmup")
].copy()

require(len(after) == 21, "Missing end telemetry")
require(len(before) == 21, "Missing start telemetry")

keys = ["arm", "round", "position"]

gpu_columns = [
    "temperature.gpu",
    "clocks.current.sm",
    "clocks.current.memory",
    "power.draw",
    "memory.used",
    "host_ram_used_MiB",
]

for table in [before, after]:

    for col in gpu_columns:
        table[col] = pd.to_numeric(
            table[col],
            errors="coerce"
        )

    require(
        not table.duplicated(keys).any(),
        "Duplicate telemetry records"
    )

before = before[keys + gpu_columns].rename(
    columns={
        c: "before_" + c
        for c in gpu_columns
    }
)

after = after[keys + gpu_columns].rename(
    columns={
        c: "after_" + c
        for c in gpu_columns
    }
)

thermal = rounds.merge(
    before,
    on=keys,
    validate="one_to_one"
).merge(
    after,
    on=keys,
    validate="one_to_one"
)

require(len(thermal) == 21, "Telemetry join mismatch")

thermal = thermal.sort_values("sequence")

thermal["temperature_change_C"] = (
    thermal["after_temperature.gpu"]
    - thermal["before_temperature.gpu"]
)

thermal["relative_latency_pct"] = 100 * (
    thermal.median_ms
    / thermal.groupby("arm").median_ms.transform("mean")
    - 1
)

thermal["within_arm_latency_ms"] = (
    thermal.median_ms
    - thermal.groupby("arm").median_ms.transform("mean")
)

print(
    thermal[[
        "sequence",
        "round",
        "arm",
        "median_ms",
        "before_temperature.gpu",
        "after_temperature.gpu",
        "after_clocks.current.sm",
        "after_power.draw",
        "relative_latency_pct",
    ]].round(3).to_string(index=False)
)

correlations = []

for col in [
    "sequence",
    "before_temperature.gpu",
    "after_temperature.gpu",
    "after_clocks.current.sm",
    "after_power.draw",
]:

    for target in [
        "median_ms",
        "relative_latency_pct"
    ]:

        g = thermal[[col, target]].dropna()

        rho = np.nan

        if (
            len(g) >= 3
            and g[col].nunique() > 1
            and g[target].nunique() > 1
        ):
            rho = float(
                spearmanr(g[col], g[target]).statistic
            )

        correlations.append({
            "variable": col,
            "latency_metric": target,
            "n_arm_rounds": len(g),
            "spearman_rho": rho,
        })

correlations = pd.DataFrame(correlations)

print("\nExploratory telemetry associations")
print(correlations.round(4).to_string(index=False))

print(
    "\nNote: telemetry is sampled at arm-round boundaries."
)

print(
    "Associations are descriptive and do not establish "
    "thermal throttling or causality."
)

# ============================================================
# 8. Timing outlier audit
# ============================================================

print("\n[8] TIMING OUTLIER AUDIT")

outlier_rows = []

for (arm, r), g in timings.groupby(["arm", "round"]):

    x = g.latency_ms.to_numpy()

    q1, q3 = np.percentile(x, [25, 75])

    iqr = q3 - q1

    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    outlier_rows.append({
        "arm": arm,
        "round": r,
        "samples": len(x),
        "q1_ms": q1,
        "q3_ms": q3,
        "iqr_ms": iqr,
        "lower_fence_ms": low,
        "upper_fence_ms": high,
        "low_outliers": int((x < low).sum()),
        "high_outliers": int((x > high).sum()),
        "removed_samples": 0,
    })

outliers = pd.DataFrame(outlier_rows)

print(
    outliers.groupby("arm")[[
        "samples",
        "low_outliers",
        "high_outliers",
        "removed_samples"
    ]].sum().loc[ARMS].to_string()
)

print("PASS all 2100 timing samples retained")

# ============================================================
# 9. FLOP reporting audit
# ============================================================

print("\n" + "=" * 76)
print("[9] FLOP REPORTING AUDIT")
print("=" * 76)

positive = operators.loc[
    operators.counted_flops.gt(0)
].copy()

positive_names = set(positive.operator)

expected_positive = {
    "aten.convolution",
    "aten.addmm",
    "aten.bmm",
}

require(
    positive_names == expected_positive,
    f"Unexpected counted operators: {positive_names}"
)

for arm in ARMS:

    total = positive.loc[
        positive.arm.eq(arm),
        "counted_flops"
    ].sum()

    expected = complexity.loc[
        complexity.arm.eq(arm)
    ].iloc[0]

    compare(
        total / 1e9,
        expected.counted_gflops,
        f"{arm}: counted GFLOPs"
    )

    compare(
        total / 2e9,
        expected.mac_based_gmacs,
        f"{arm}: GMACs"
    )

# Distinguish observed high-level operators from
# lower-level operators counted by the FLOP profiler.

operator_mapping = {
    "aten.conv2d": "aten.convolution",
    "aten.linear": "aten.addmm",
    "aten.matmul": "aten.bmm",
}

arithmetic_without_count = {
    "aten.add",
    "aten.mul",
    "aten.div",
    "aten.batch_norm",
    "aten.layer_norm",
    "aten.gelu",
    "aten.relu_",
    "aten.softmax",
    "aten.upsample_bilinear2d",
}

layout_ops = {
    "aten.cat",
    "aten.contiguous",
    "aten.flatten",
    "aten.permute",
    "aten.reshape",
    "aten.slice",
    "aten.to",
    "aten.transpose",
    "aten.view",
    "aten.zeros_like",
}

audit_rows = []

for op in sorted(operators.operator.unique()):

    g = operators.loc[operators.operator.eq(op)]

    if op in positive_names:

        status = "directly_counted"
        mapped = op

    elif op in operator_mapping:

        status = "high_level_counterpart"
        mapped = operator_mapping[op]

    elif op in arithmetic_without_count:

        status = "no_separate_positive_count"
        mapped = ""

    elif op in layout_ops:

        status = "layout_or_memory"
        mapped = ""

    elif op == "aten.dropout":

        status = "inactive_in_eval_mode"
        mapped = ""

    else:

        status = "requires_review"
        mapped = ""

    audit_rows.append({
        "operator": op,
        "reporting_status": status,
        "possible_lower_level_counterpart": mapped,
        "arms": int(g.arm.nunique()),
        "observed_calls": int(g.observed_calls.sum()),
        "counted_flops": int(g.counted_flops.sum()),
    })

operator_audit = pd.DataFrame(audit_rows)

print(operator_audit.to_string(index=False))

print("\nPASS counted FLOP arithmetic reproduced")

print(
    "High-level counterparts are reporting annotations, "
    "not independently verified one-to-one call mappings."
)

print(
    "Do not report counted GFLOPs as exhaustive FLOPs."
)

# ============================================================
# 10. Historical E8 timing comparison
# ============================================================

print("\n" + "=" * 76)
print("[10] HISTORICAL E8 VS CURRENT E11")
print("=" * 76)

historical_refs = {
    "no_llr": {
        "median_ms": 44.958,
        "p95_ms": 47.518,
        "fps": 22.502,
    },
    "raw_msi": {
        "median_ms": 59.554,
        "p95_ms": 65.401,
        "fps": 16.575,
    },
}

history_rows = []

for arm, previous in historical_refs.items():

    current = indexed.loc[arm]

    history_rows.append({
        "arm": arm,
        "E8_median_ms": previous["median_ms"],
        "E11_median_ms": current.median_ms,
        "delta_ms": (
            current.median_ms - previous["median_ms"]
        ),
        "delta_pct": 100 * (
            current.median_ms
            / previous["median_ms"] - 1
        ),
        "E8_p95_ms": previous["p95_ms"],
        "E11_p95_ms": current.p95_ms,
        "E8_fps": previous["fps"],
        "E11_fps": current.fps,
    })

history = pd.DataFrame(history_rows)

print(history.round(4).to_string(index=False))

print("\nE8: PyTorch 2.11.0+cu130 | CUDA 13.0")
print("E11: PyTorch 2.11.0+cu128 | CUDA 12.8")

print(
    "Historical timing is descriptive only. "
    "Do not pool different sessions."
)

# ============================================================
# 11. Export validation evidence
# ============================================================

tables = {
    "numerical_checks": checks,
    "round_stability": stability,
    "paired_round_contrasts": pairs,
    "main_contrasts": selected_pairs,
    "thermal_audit": thermal,
    "telemetry_correlations": correlations,
    "outlier_audit": outliers,
    "operator_audit": operator_audit,
    "historical_comparison": history,
}

outputs = {}

for name, table in tables.items():

    path = OUT / f"E11_06_{name}.csv"

    table.to_csv(path, index=False)

    outputs[name] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

drift_count = int(
    stability.monotonic_increase.sum()
)

inconsistent_count = int(
    (~selected_pairs.consistent_direction).sum()
)

validation = {
    "status": "PASS",
    "experiment": "E11.06",
    "timing_report": str(report_path),
    "timing_report_sha256": sha(report_path),
    "protocol_sha256": sha(protocol_path),
    "complexity_report_sha256": sha(complexity_path),
    "arms": ARMS,
    "timed_forwards": len(timings),
    "reported_warmup_forwards": 630,
    "arm_rounds": len(rounds),
    "telemetry_records": len(telemetry),
    "numerical_checks": len(checks),
    "maximum_numerical_error": float(
        checks.absolute_error.max()
    ),
    "removed_samples": 0,
    "arms_with_monotonic_latency_increase": drift_count,
    "main_pairs_with_direction_changes": inconsistent_count,
    "full_flops_claim_supported": False,
    "same_session_comparison_required": True,
    "temperature_causality_established": False,
    "limitations": [
        "Three measurement rounds per configuration.",
        "Potential temporal drift during sequential profiling.",
        "Telemetry recorded at arm-round boundaries.",
        "Small latency differences require cautious interpretation.",
        "Counted FLOPs exclude unsupported arithmetic operations.",
        "Latency excludes preprocessing and postprocessing.",
        "Jetson was not measured."
    ],
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

validation_path = OUT / "E11_06_PASS.json"

validation_path.write_text(
    json.dumps(validation, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL VALIDATION")
print("=" * 76)

print("Models:", len(ARMS))
print("Timing samples:", len(timings))
print("Arm-rounds:", len(rounds))
print("Numerical checks:", len(checks))
print("Removed samples: 0")
print("Increasing round medians:", drift_count, "/ 7")
print("Main pairs with direction changes:", inconsistent_count)
print("Output:", OUT)
print("Report:", validation_path)
print("SHA-256:", sha(validation_path))
print(f"Elapsed: {time.perf_counter()-START:.1f} s")

print(
    "E11.06 VALIDATION PASS | "
    "2100 samples | 21 arm-rounds | "
    "stability and operator audit completed"
)