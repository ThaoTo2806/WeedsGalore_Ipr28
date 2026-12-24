
from pathlib import Path
import sys
import json
import time
import hashlib
import gc

import numpy as np
import pandas as pd
import torch

START = time.perf_counter()

WORK = Path("/kaggle/working")
REPO = WORK / "WeedsGalore_Ipr28"
OUT = WORK / "E11_evaluation/T4"

PROTOCOL = (
    WORK / "e11_checks/E11_02_protocol"
    / "E11_02_protocol.json"
)

EXPECTED_PROTOCOL_SHA = (
    "f0fe92a7d266c26e2b629b4ff257fdeccfdffb133843639f1de6140302e907c4"
)

EXPECTED_INPUT_SHA = (
    "0fd9c89979c3d9b145502038680f819bfafe380bd8edcd5392f4d29ef1bde2ae"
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

EXPECTED_PARAMS = {
    "no_llr":       24401155,
    "f1":           24608739,
    "encoder_h2":   24609267,
    "raw_rgb":      24607827,
    "raw_rgb_nir":  24607827,
    "raw_rgb_re":   24607827,
    "raw_msi":      24607827,
}

EXPECTED_SOURCE = {
    "no_llr": "none",
    "f1": "f1",
    "encoder_h2": "encoder_h2",
    "raw_rgb": "raw_rgb",
    "raw_rgb_nir": "raw_rgb_nir",
    "raw_rgb_re": "raw_rgb_re",
    "raw_msi": "raw",
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

print("=" * 76)
print("E11.05 | OFFICIAL SEVEN-ARM T4 BENCHMARK")
print("=" * 76)

# ------------------------------------------------------------
# 1. Verify locked protocol
# ------------------------------------------------------------

require(PROTOCOL.is_file(), "Missing E11.02 protocol")

require(
    sha(PROTOCOL) == EXPECTED_PROTOCOL_SHA,
    "E11.02 protocol checksum mismatch"
)

protocol = json.loads(
    PROTOCOL.read_text(encoding="utf-8")
)

require(protocol["status"] == "LOCKED", "Protocol not locked")
require(set(protocol["arms"]) == set(ARMS), "Unexpected arms")

print("\n[1] LOCKED PROTOCOL")
print("PASS E11.02 protocol SHA-256")

for path_key, hash_key in [
    ("input_path", "input_sha256"),
    ("checkpoint_manifest", "checkpoint_manifest_sha256"),
    ("quality_reference", "quality_reference_sha256"),
    ("model_loader", "model_loader_sha256"),
    ("schedule_path", "schedule_sha256"),
]:
    p = Path(protocol[path_key])

    require(p.is_file(), f"Missing file: {p}")
    require(
        sha(p) == protocol[hash_key],
        f"Checksum mismatch: {p}"
    )

    print("PASS", p.name)

# ------------------------------------------------------------
# 2. Device and precision
# ------------------------------------------------------------

require(torch.cuda.is_available(), "CUDA unavailable")

device = torch.device("cuda:0")
torch.cuda.set_device(device)

require(
    "T4" in torch.cuda.get_device_name(0),
    "Expected Tesla T4"
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

require(
    not torch.backends.cuda.matmul.allow_tf32
    and not torch.backends.cudnn.allow_tf32,
    "TF32 must be disabled"
)

print("\n[2] DEVICE")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
print("Matmul TF32:", torch.backends.cuda.matmul.allow_tf32)
print("cuDNN TF32:", torch.backends.cudnn.allow_tf32)

# ------------------------------------------------------------
# 3. Original E8 input
# ------------------------------------------------------------

input_path = Path(protocol["input_path"])

require(
    sha(input_path) == EXPECTED_INPUT_SHA,
    "Original E8 input mismatch"
)

arr = np.load(input_path, allow_pickle=False)

require(
    arr.shape == (1, 5, 600, 600),
    "Unexpected input shape"
)

require(arr.dtype == np.float32, "Input must be FP32")
require(np.isfinite(arr).all(), "Non-finite input")

x = torch.from_numpy(
    np.ascontiguousarray(arr)
).to(device)

x_original = x.clone()

print("\n[3] ORIGINAL E8 INPUT")
print("Shape:", tuple(x.shape))
print("Dtype:", x.dtype)
print("Device:", x.device)
print("PASS original input")

# ------------------------------------------------------------
# 4. Import verified E9 model loader
# ------------------------------------------------------------

loader = Path(protocol["model_loader"])

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src/scripts"))
sys.path.insert(0, str(loader.parent))

import importlib.util

spec = importlib.util.spec_from_file_location(
    "e9_replay", loader
)

replay = importlib.util.module_from_spec(spec)
sys.modules["e9_replay"] = replay
spec.loader.exec_module(replay)

require(
    hasattr(replay, "get_model"),
    "E9 get_model() unavailable"
)

print("\n[4] MODEL LOADER")
print("Source:", replay.__file__)
print("PASS verified E9 model loader")

# Reapply precision settings after external imports.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False

# ------------------------------------------------------------
# 5. Checkpoint manifest
# ------------------------------------------------------------

df = pd.read_csv(
    protocol["checkpoint_manifest"]
).fillna("")

print("\n[5] CHECKPOINT MANIFEST")
print("Columns:", df.columns.tolist())

df = df[
    df["arm"].isin(ARMS)
    & df["seed"].astype(int).eq(0)
    & df["fold"].eq("lodo_2023-05-25")
].copy()

require(len(df) == 7, f"Expected 7 rows, got {len(df)}")
require(df.arm.nunique() == 7, "Duplicate or missing arm")

print("PASS 7 checkpoints | part 01 | seed 0")

# ------------------------------------------------------------
# 6. Strict load and inference
# ------------------------------------------------------------



import subprocess
import platform
import zipfile
import csv

from datetime import datetime, timezone

# ------------------------------------------------------------
# 6. Verify historical evidence
# ------------------------------------------------------------

SMOKE = WORK / "e11_checks/E11_03_smoke"
COMPLEXITY = WORK / "E11_evaluation/complexity"

smoke_report = json.loads(
    (SMOKE / "E11_03_PASS.json").read_text()
)

complexity_report = json.loads(
    (COMPLEXITY / "E11_04_PASS.json").read_text()
)

require(
    complexity_report["status"] == "PASS",
    "E11.04 not passed"
)

require(
    complexity_report["protocol_sha256"] == sha(PROTOCOL),
    "Protocol mismatch"
)

for item in complexity_report["outputs"].values():
    require(
        sha(item["path"]) == item["sha256"],
        f"Complexity evidence mismatch: {item['path']}"
    )

smoke_df = pd.read_csv(
    smoke_report["summary"]
).set_index("arm")

# ------------------------------------------------------------
# 7. Locked schedule
# ------------------------------------------------------------

schedule = pd.read_csv(protocol["schedule_path"])

print("\n[6] BENCHMARK SCHEDULE")
print(schedule.to_string(index=False))

required_columns = {
    "round", "position", "arm"
}

require(
    required_columns.issubset(schedule.columns),
    "Unexpected schedule schema"
)

schedule = schedule.sort_values(
    ["round", "position"]
).reset_index(drop=True)

require(len(schedule) == 21, "Expected 21 arm-rounds")

require(
    set(schedule["round"]) == {1, 2, 3},
    "Expected rounds 1, 2, 3"
)

expected_shifts = [0, 2, 5]

for r, shift in enumerate(expected_shifts, 1):

    part = schedule.loc[
        schedule["round"].eq(r)
    ]

    expected_order = ARMS[shift:] + ARMS[:shift]

    require(
        part.arm.tolist() == expected_order,
        f"Round {r}: order mismatch"
    )

    require(
        part.position.tolist() == list(range(1, 8)),
        f"Round {r}: position mismatch"
    )

WARMUP = 30
TIMED = 100
ROUNDS = 3

if "warmup" in schedule.columns:
    require(
        schedule.warmup.eq(WARMUP).all(),
        "Warm-up schedule mismatch"
    )

if "timed_runs" in schedule.columns:
    require(
        schedule.timed_runs.eq(TIMED).all(),
        "Timed runs schedule mismatch"
    )

measurement = protocol["measurement"]

for key, value in {
    "warmup_per_arm_round": 30,
    "timed_per_arm_round": 100,
    "rounds": 3,
    "total_timed_per_arm": 300,
    "total_timed_forwards": 2100,
    "total_warmup_forwards": 630,
}.items():

    require(
        int(measurement[key]) == value,
        f"Protocol setting mismatch: {key}"
    )

print("\nPASS locked measurement schedule")

# ------------------------------------------------------------
# 8. Runtime
# ------------------------------------------------------------

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

runtime = {
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(0),
    "device": str(device),
    "cudnn_benchmark": torch.backends.cudnn.benchmark,
    "cudnn_deterministic": torch.backends.cudnn.deterministic,
    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    "gpu_total_memory_MiB": (
        torch.cuda.get_device_properties(0).total_memory
        / 2**20
    ),
}

for key in ["python", "torch", "cuda", "cudnn", "gpu"]:

    require(
        str(runtime[key]) == str(protocol["runtime"][key]),
        f"Runtime changed: {key}"
    )

print("\n[7] EFFECTIVE RUNTIME")
print(json.dumps(runtime, indent=2))

# Remove the extra smoke-test input copy from GPU memory.
input_cpu_reference = x_original.detach().cpu().clone()
del x_original

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize(device)

# ------------------------------------------------------------
# 9. Output directory
# ------------------------------------------------------------

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

RUN = OUT / f"run_{timestamp}"
RUN.mkdir(parents=True, exist_ok=False)

print("\nRun directory:", RUN)

# ------------------------------------------------------------
# 10. GPU telemetry
# ------------------------------------------------------------

GPU_FIELDS = [
    "index",
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "temperature.gpu",
    "pstate",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.current.memory",
    "utilization.gpu",
]

def read_telemetry(stage, arm="", round_id=0, position=0):

    record = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "stage": stage,
        "arm": arm,
        "round": round_id,
        "position": position,
    }

    try:

        result = subprocess.run(
            [
                "nvidia-smi",
                "-i", "0",
                "--query-gpu=" + ",".join(GPU_FIELDS),
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        values = next(
            csv.reader([result.stdout.strip()])
        )

        if len(values) != len(GPU_FIELDS):
            raise ValueError("GPU telemetry field mismatch")

        for key, value in zip(GPU_FIELDS, values):
            record[key] = value.strip()

        record["gpu_telemetry_ok"] = True

    except Exception as e:

        record["gpu_telemetry_ok"] = False
        record["telemetry_error"] = str(e)

    try:

        mem = {}

        for line in Path("/proc/meminfo").read_text().splitlines():

            if ":" in line:
                key, value = line.split(":", 1)
                mem[key] = int(value.strip().split()[0])

        record["host_ram_total_MiB"] = (
            mem["MemTotal"] / 1024
        )

        record["host_ram_available_MiB"] = (
            mem["MemAvailable"] / 1024
        )

        record["host_ram_used_MiB"] = (
            mem["MemTotal"] - mem["MemAvailable"]
        ) / 1024

    except Exception as e:

        record["ram_error"] = str(e)

    return record

# ------------------------------------------------------------
# 11. Verify all checkpoints before benchmark
# ------------------------------------------------------------

print("\n[8] CHECKPOINT VERIFICATION")

for row in df.itertuples(index=False):

    p = Path(row.checkpoint)

    if not str(getattr(row, "member", "")).strip():

        actual_sha = sha(p)

    else:

        with zipfile.ZipFile(p) as z:
            with z.open(row.member) as f:
                actual_sha = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()

    require(
        actual_sha == protocol["checkpoint_hashes"][row.arm],
        f"{row.arm}: checkpoint SHA mismatch"
    )

    print(f"PASS {row.arm:16s} | {actual_sha[:12]}")

# ------------------------------------------------------------
# 12. Benchmark
# ------------------------------------------------------------

timings = []
rounds_data = []
telemetry = []

telemetry.append(
    read_telemetry("benchmark_start")
)

warmup_count = 0
timed_count = 0

print("\n" + "=" * 76)
print("E11.05 | OFFICIAL TIMING")
print("=" * 76)

print("GPU:", torch.cuda.get_device_name(0))
print("FP32 | batch 1 | TTA none | TF32 disabled")
print("Input:", tuple(x.shape))
print("30 warm-up + 100 timed forwards per arm-round")
print("Timing: synchronized wall time")
print("Scope: GPU input to GPU logits")
print()

benchmark_start = time.perf_counter()

for sequence, record in enumerate(
    schedule.to_dict("records"), 1
):

    arm = record["arm"]
    round_id = int(record["round"])
    position = int(record["position"])

    row = next(
        df.loc[df.arm.eq(arm)].itertuples(index=False)
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    model, flags, config_path = replay.get_model(
        row, device
    )

    model.eval()

    require(
        not model.training,
        f"{arm}: training mode"
    )

    require(
        flags.get("llr_source") == EXPECTED_SOURCE[arm],
        f"{arm}: LLR source mismatch"
    )

    require(
        sha(config_path)
        == smoke_df.loc[arm, "config_sha256"],
        f"{arm}: configuration changed"
    )

    params = sum(
        p.numel() for p in model.parameters()
    )

    require(
        params == EXPECTED_PARAMS[arm],
        f"{arm}: parameter mismatch"
    )

    require(
        not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        f"{arm}: TF32 enabled"
    )

    require(
        all(
            p.dtype == torch.float32
            for p in model.parameters()
            if p.is_floating_point()
        ),
        f"{arm}: model precision mismatch"
    )

    # Telemetry is collected outside timed forwards.
    telemetry.append(
        read_telemetry(
            "before_warmup",
            arm,
            round_id,
            position
        )
    )

    samples = []

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):

            # ----------------------------
            # Warm-up
            # ----------------------------

            for j in range(WARMUP):

                y = model(x)

                warmup_count += 1

                if j == WARMUP - 1:

                    require(
                        tuple(y.shape) == (1, 3, 600, 600),
                        f"{arm}: invalid warm-up logits"
                    )

                    require(
                        y.dtype == torch.float32,
                        f"{arm}: invalid output dtype"
                    )

                    require(
                        torch.isfinite(y).all().item(),
                        f"{arm}: invalid warm-up output"
                    )

                del y

            torch.cuda.synchronize(device)

            # ----------------------------
            # Memory baseline
            # ----------------------------

            torch.cuda.reset_peak_memory_stats(device)

            allocated_before = (
                torch.cuda.memory_allocated(device)
                / 2**20
            )

            reserved_before = (
                torch.cuda.memory_reserved(device)
                / 2**20
            )

            # ----------------------------
            # Official timing
            # ----------------------------

            for j in range(TIMED):

                torch.cuda.synchronize(device)

                t0 = time.perf_counter_ns()

                y = model(x)

                torch.cuda.synchronize(device)

                t1 = time.perf_counter_ns()

                latency_ms = (t1 - t0) / 1e6

                samples.append(latency_ms)

                timed_count += 1

                timings.append({
                    "arm": arm,
                    "round": round_id,
                    "position": position,
                    "sequence": sequence,
                    "iteration": j + 1,
                    "latency_ms": latency_ms,
                })

                if j < TIMED - 1:
                    del y

            # Capture memory before auxiliary validation.
            peak_allocated = (
                torch.cuda.max_memory_allocated(device)
                / 2**20
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved(device)
                / 2**20
            )

            require(
                tuple(y.shape) == (1, 3, 600, 600),
                f"{arm}: invalid timed logits"
            )

            require(
                y.dtype == torch.float32
                and torch.isfinite(y).all().item(),
                f"{arm}: invalid timed output"
            )

            del y

    torch.cuda.synchronize(device)

    end_telemetry = read_telemetry(
        "after_timing",
        arm,
        round_id,
        position
    )

    telemetry.append(end_telemetry)

    require(
        torch.equal(x.detach().cpu(), input_cpu_reference),
        f"{arm}: input modified"
    )

    samples = np.asarray(samples, dtype=np.float64)

    require(
        len(samples) == TIMED,
        f"{arm}: missing timing samples"
    )

    require(
        np.isfinite(samples).all()
        and (samples > 0).all(),
        f"{arm}: invalid timings"
    )

    median_ms = float(np.median(samples))
    mean_ms = float(samples.mean())
    p95_ms = float(np.percentile(samples, 95))
    fps = float(1000.0 / mean_ms)

    rounds_data.append({
        "arm": arm,
        "round": round_id,
        "position": position,
        "sequence": sequence,
        "samples": len(samples),
        "warmup": WARMUP,
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "fps": fps,
        "min_ms": float(samples.min()),
        "max_ms": float(samples.max()),
        "sd_ms": float(samples.std(ddof=1)),
        "allocated_before_MiB": allocated_before,
        "reserved_before_MiB": reserved_before,
        "peak_allocated_MiB": peak_allocated,
        "peak_reserved_MiB": peak_reserved,
        "incremental_peak_MiB": (
            peak_allocated - allocated_before
        ),
        "temperature_end_C": end_telemetry.get(
            "temperature.gpu", None
        ),
        "sm_clock_end_MHz": end_telemetry.get(
            "clocks.current.sm", None
        ),
    })

    print(
        f"[{sequence:02d}/21] "
        f"R{round_id} | pos {position} | "
        f"{arm:16s} | "
        f"median {median_ms:.3f} ms | "
        f"p95 {p95_ms:.3f} ms | "
        f"{fps:.2f} FPS | "
        f"peak {peak_allocated:.1f} MiB | "
        f"{end_telemetry.get('temperature.gpu', '?')} C",
        flush=True
    )

    # Save intermediate evidence after every arm-round.
    pd.DataFrame(timings).to_csv(
        RUN / "E11_05_T4_timings.csv",
        index=False
    )

    pd.DataFrame(rounds_data).to_csv(
        RUN / "E11_05_T4_rounds.csv",
        index=False
    )

    pd.DataFrame(telemetry).to_csv(
        RUN / "E11_05_T4_telemetry.csv",
        index=False
    )

    del model

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

benchmark_elapsed = time.perf_counter() - benchmark_start

telemetry.append(
    read_telemetry("benchmark_end")
)

# ------------------------------------------------------------
# 13. Validate sample coverage
# ------------------------------------------------------------

timing_df = pd.DataFrame(timings)
round_df = pd.DataFrame(rounds_data)
telemetry_df = pd.DataFrame(telemetry)

require(warmup_count == 630, "Warm-up count mismatch")
require(timed_count == 2100, "Timed count mismatch")

require(len(timing_df) == 2100, "Missing samples")
require(len(round_df) == 21, "Missing arm-rounds")

require(
    timing_df.groupby("arm").size().eq(300).all(),
    "Expected 300 measurements per arm"
)

require(
    timing_df.groupby(
        ["arm", "round"]
    ).size().eq(100).all(),
    "Expected 100 measurements per arm-round"
)

require(
    not timing_df.duplicated(
        ["arm", "round", "iteration"]
    ).any(),
    "Duplicate timing sample"
)

require(
    np.isfinite(timing_df.latency_ms).all()
    and timing_df.latency_ms.gt(0).all(),
    "Invalid latency values"
)

# ------------------------------------------------------------
# 14. Aggregate all 300 timings per model
# ------------------------------------------------------------

summary_rows = []

for arm in ARMS:

    subset = timing_df.loc[
        timing_df.arm.eq(arm),
        "latency_ms"
    ].to_numpy()

    arm_rounds = round_df.loc[
        round_df.arm.eq(arm)
    ]

    summary_rows.append({
        "arm": arm,
        "samples": len(subset),
        "rounds": len(arm_rounds),
        "mean_ms": float(subset.mean()),
        "median_ms": float(np.median(subset)),
        "p95_ms": float(np.percentile(subset, 95)),
        "fps": float(1000.0 / subset.mean()),
        "sd_ms": float(subset.std(ddof=1)),
        "min_ms": float(subset.min()),
        "max_ms": float(subset.max()),
        "peak_allocated_MiB": float(
            arm_rounds.peak_allocated_MiB.max()
        ),
        "peak_reserved_MiB": float(
            arm_rounds.peak_reserved_MiB.max()
        ),
        "incremental_peak_MiB": float(
            arm_rounds.incremental_peak_MiB.max()
        ),
        "round_median_min_ms": float(
            arm_rounds.median_ms.min()
        ),
        "round_median_max_ms": float(
            arm_rounds.median_ms.max()
        ),
    })

summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 76)
print("T4 | 300 TIMED FORWARDS PER MODEL")
print("=" * 76)

print(
    summary[[
        "arm",
        "samples",
        "median_ms",
        "p95_ms",
        "fps",
        "peak_allocated_MiB",
        "peak_reserved_MiB"
    ]].round(3).to_string(index=False)
)

# ------------------------------------------------------------
# 15. Main latency contrasts
# ------------------------------------------------------------

pairs = [
    ("raw_msi", "no_llr"),
    ("f1", "no_llr"),
    ("raw_rgb_nir", "no_llr"),
    ("raw_rgb_nir", "raw_msi"),
    ("raw_rgb_nir", "f1"),
    ("raw_rgb_nir", "raw_rgb"),
    ("raw_rgb_re", "raw_rgb"),
    ("raw_msi", "f1"),
    ("encoder_h2", "f1"),
]

indexed = summary.set_index("arm")

contrasts = []

for arm, ref in pairs:

    a = indexed.loc[arm]
    b = indexed.loc[ref]

    contrasts.append({
        "arm": arm,
        "reference": ref,
        "median_delta_ms": (
            a.median_ms - b.median_ms
        ),
        "median_delta_pct": 100 * (
            a.median_ms / b.median_ms - 1
        ),
        "p95_delta_ms": (
            a.p95_ms - b.p95_ms
        ),
        "fps_delta": a.fps - b.fps,
        "peak_allocated_delta_MiB": (
            a.peak_allocated_MiB
            - b.peak_allocated_MiB
        ),
    })

contrast_df = pd.DataFrame(contrasts)

print("\nLATENCY CONTRASTS")
print("Negative latency delta = faster")

print(
    contrast_df.round(4).to_string(index=False)
)

# ------------------------------------------------------------
# 16. Round-level stability
# ------------------------------------------------------------

round_pivot = round_df.pivot(
    index="round",
    columns="arm",
    values="median_ms"
)[ARMS]

print("\nMEDIAN LATENCY BY ROUND (ms)")
print(round_pivot.round(3).to_string())

paired_rounds = []

for arm, ref in pairs:

    for r in range(1, 4):

        paired_rounds.append({
            "arm": arm,
            "reference": ref,
            "round": r,
            "median_delta_ms": float(
                round_pivot.loc[r, arm]
                - round_pivot.loc[r, ref]
            ),
        })

paired_round_df = pd.DataFrame(paired_rounds)

print("\nRGB + NIR | ROUND-LEVEL CONTRASTS")

print(
    paired_round_df.loc[
        paired_round_df.arm.eq("raw_rgb_nir")
    ].pivot(
        index="round",
        columns="reference",
        values="median_delta_ms"
    ).round(4).to_string()
)

# ------------------------------------------------------------
# 17. Telemetry summary
# ------------------------------------------------------------

print("\nGPU TELEMETRY")

telemetry_ok = bool(
    telemetry_df["gpu_telemetry_ok"].all()
)

print("Telemetry records:", len(telemetry_df))
print("All queries successful:", telemetry_ok)

for col in [
    "temperature.gpu",
    "clocks.current.sm",
    "clocks.current.memory",
    "power.draw",
    "memory.used",
    "host_ram_used_MiB"
]:

    if col in telemetry_df.columns:

        values = pd.to_numeric(
            telemetry_df[col],
            errors="coerce"
        ).dropna()

        if len(values):

            print(
                f"{col:25s} | "
                f"min {values.min():.2f} | "
                f"max {values.max():.2f}"
            )

# ------------------------------------------------------------
# 18. Export evidence
# ------------------------------------------------------------

tables = {
    "timings": timing_df,
    "rounds": round_df,
    "summary": summary,
    "telemetry": telemetry_df,
    "contrasts": contrast_df,
    "paired_rounds": paired_round_df,
}

outputs = {}

for key, table in tables.items():

    path = RUN / f"E11_05_T4_{key}.csv"

    table.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(table),
    }

runtime_path = RUN / "E11_05_runtime.json"

runtime_path.write_text(
    json.dumps(runtime, indent=2),
    encoding="utf-8"
)

outputs["runtime"] = {
    "path": str(runtime_path),
    "sha256": sha(runtime_path),
}

report = {
    "status": "PASS" if telemetry_ok else "REVIEW_REQUIRED",
    "experiment": "E11.05",
    "run_id": timestamp,
    "run_directory": str(RUN),
    "protocol": str(PROTOCOL),
    "protocol_sha256": sha(PROTOCOL),
    "script_sha256": sha(__file__),
    "smoke_report_sha256": sha(
        SMOKE / "E11_03_PASS.json"
    ),
    "complexity_report_sha256": sha(
        COMPLEXITY / "E11_04_PASS.json"
    ),
    "runtime": runtime,
    "arms": ARMS,
    "input_sha256": sha(input_path),
    "precision": "FP32",
    "tf32": False,
    "batch_size": 1,
    "tta": "none",
    "warmup_per_arm_round": WARMUP,
    "timed_per_arm_round": TIMED,
    "rounds": ROUNDS,
    "total_warmup_forwards": warmup_count,
    "total_timed_forwards": timed_count,
    "timed_per_arm": 300,
    "timing_method": (
        "perf_counter_ns with CUDA synchronization "
        "before and after each forward"
    ),
    "timing_scope": (
        "Device-resident input to device-resident logits"
    ),
    "fps_formula": "1000 / mean_latency_ms",
    "memory_unit": "MiB",
    "memory_method": (
        "PyTorch peak allocated and reserved memory "
        "after warm-up, maximum across three rounds"
    ),
    "telemetry_sampling": (
        "Before warm-up and after timing for every "
        "arm-round, plus benchmark start and end"
    ),
    "telemetry_ok": telemetry_ok,
    "outputs": outputs,
    "benchmark_elapsed_s": benchmark_elapsed,
    "elapsed_s": time.perf_counter() - START,
}

report_path = RUN / (
    "E11_05_PASS.json"
    if telemetry_ok
    else "E11_05_REVIEW.json"
)

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

if telemetry_ok:

    latest = OUT / "E11_05_latest_PASS.json"

    latest.write_text(
        json.dumps({
            "run_directory": str(RUN),
            "report": str(report_path),
            "report_sha256": sha(report_path),
        }, indent=2),
        encoding="utf-8"
    )

print("\n" + "=" * 76)
print("Output:", RUN)
print("Report:", report_path)
print("Report SHA-256:", sha(report_path))
print("Warm-up forwards:", warmup_count)
print("Timed forwards:", timed_count)

print(
    f"Benchmark elapsed: {benchmark_elapsed/60:.2f} min"
)

print(
    f"Total elapsed: {(time.perf_counter()-START)/60:.2f} min"
)

if telemetry_ok:

    print(
        "E11.05 TIMING PASS | "
        "7 arms | 21 arm-rounds | "
        "2100 timed forwards | telemetry recorded"
    )

else:

    print(
        "E11.05 REVIEW REQUIRED | "
        "Timing completed, inspect telemetry"
    )
