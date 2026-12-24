# ============================================================
# E11.02 | BENCHMARK PROTOCOL LOCK
# Seven-arm same-session Tesla T4 benchmark
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import torch
import hashlib
import json
import platform
import subprocess
import shutil
import time

t0 = time.time()

W = Path("/kaggle/working")

INV = (
    W / "e11_checks/E11_01_inventory"
    / "E11_01_inventory.json"
)

OUT = W / "e11_checks/E11_02_protocol"
OUT.mkdir(parents=True, exist_ok=True)

KIT = Path(
    "/kaggle/input/datasets/thaoxanh883/"
    "weedsgalore-e8-t4-jetson-kit"
)

print("=" * 76)
print("E11.02 | BENCHMARK PROTOCOL LOCK")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

# ============================================================
# 1. Validate E11.01
# ============================================================

require(INV.exists(), "Missing E11.01 inventory")

inv = json.loads(INV.read_text())

require(
    inv["verified_checkpoints"] == 7,
    "Expected seven verified checkpoints"
)

require(
    inv["profiler_available"],
    "Missing FLOPs profiler"
)

manifest = Path(inv["checkpoint_manifest"])
quality = Path(inv["quality_reference"])
loader = Path(inv["e9_replay"])

for p, expected in [
    (manifest, inv["checkpoint_manifest_sha256"]),
    (quality, inv["quality_reference_sha256"]),
    (loader, inv["e9_replay_sha256"])
]:

    require(
        p.exists() and sha(p) == expected,
        f"SHA mismatch: {p}"
    )

arms = inv["arms"]

print("PASS E11.01 verified evidence")

# ============================================================
# 2. Locate original E8 input
# ============================================================

print("\n[1] ORIGINAL E8 INPUT")

expected_input = (
    "0fd9c89979c3d9b145502038680f819b"
    "fafe380bd8edcd5392f4d29ef1bde2ae"
)

expected_protocol = (
    "572d26481b27d344d19c31f42a2aad97"
    "c05728cce814e99c9e48a18f603fe1a3"
)

roots = []

if KIT.exists():
    roots.append(KIT)

dataset_root = Path("/kaggle/input/datasets")

if dataset_root.exists():

    for p in dataset_root.glob("*/*"):

        if p.is_dir() and "e8" in p.name.lower():
            roots.append(p)

for p in Path("/kaggle/input").glob("*"):

    if p.is_dir() and "e8" in p.name.lower():
        roots.append(p)

roots = list(dict.fromkeys(roots))

require(
    len(roots) > 0,
    "Chưa tìm thấy dataset E8. "
    "Hãy Add Input E8 T4 Jetson Kit."
)

input_path = None
protocol_path = None

for root in roots:

    print("Search:", root)

    for p in root.rglob("*.npy"):

        if "input" not in p.name.lower():
            continue

        digest = sha(p)

        print(
            "Input:",
            p.name,
            "| SHA:",
            digest[:16]
        )

        if digest == expected_input:
            input_path = p

    for p in root.rglob("*.json"):

        if "protocol" not in p.name.lower():
            continue

        digest = sha(p)

        if digest == expected_protocol:
            protocol_path = p

require(
    input_path is not None,
    "Original E8 input SHA-256 not found"
)

x = np.load(
    input_path,
    allow_pickle=False
)

require(
    x.shape == (1, 5, 600, 600),
    "Wrong input dimensions"
)

require(
    x.dtype == np.float32,
    "Expected float32 input"
)

require(
    np.isfinite(x).all(),
    "Non-finite input"
)

locked_input = OUT / "E11_input_fp32_1x5x600x600.npy"

shutil.copyfile(input_path, locked_input)

require(
    sha(locked_input) == expected_input,
    "Input copy verification failed"
)

print("\nPASS original E8 locked input")
print("Shape:", x.shape)
print("Dtype:", x.dtype)
print("Minimum:", float(x.min()))
print("Maximum:", float(x.max()))
print("SHA-256:", sha(locked_input))

# ============================================================
# 3. Recover historical protocol
# ============================================================

print("\n[2] E8 PROTOCOL")

if protocol_path is not None:

    old = json.loads(protocol_path.read_text())

    old_copy = OUT / "E8_original_protocol.json"

    shutil.copyfile(protocol_path, old_copy)

    print("PASS original E8 protocol SHA-256")
    print("Protocol:", protocol_path)

    print("\nHistorical measurement settings:")

    for key, value in old.items():

        if any(token in key.lower() for token in [
            "timing",
            "benchmark",
            "warm",
            "precision",
            "round",
            "repeat",
            "runtime",
            "device"
        ]):

            print(
                key,
                json.dumps(
                    value,
                    default=str
                )[:1600]
            )

else:

    print(
        "WARNING: Exact historical protocol file not found."
    )

    print(
        "Using documented E8 measurement settings."
    )

# ============================================================
# 4. GPU and runtime
# ============================================================

print("\n[3] CURRENT ENVIRONMENT")

require(
    torch.cuda.is_available(),
    "CUDA unavailable"
)

device = torch.device("cuda:0")

gpu = torch.cuda.get_device_name(0)

require("T4" in gpu, "Expected Tesla T4")

runtime = {
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "gpu": gpu,
    "device": "cuda:0",
    "transformers": inv["transformers"],
    "cudnn_benchmark": bool(
        torch.backends.cudnn.benchmark
    ),
    "cudnn_deterministic": bool(
        torch.backends.cudnn.deterministic
    ),
    "matmul_allow_tf32": bool(
        torch.backends.cuda.matmul.allow_tf32
    ),
    "cudnn_allow_tf32": bool(
        torch.backends.cudnn.allow_tf32
    )
}

print(json.dumps(runtime, indent=2))

query = (
    "index,name,driver_version,memory.total,"
    "memory.used,temperature.gpu,pstate,"
    "power.draw,power.limit,clocks.sm,clocks.mem"
)

telemetry = subprocess.run(
    [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv"
    ],
    capture_output=True,
    text=True
)

print("\nInitial GPU telemetry:")
print(telemetry.stdout)

(OUT / "E11_initial_telemetry.csv").write_text(
    telemetry.stdout
)

# ============================================================
# 5. Verify selected checkpoints and quality results
# ============================================================

print("\n[4] SEVEN-ARM BENCHMARK")

ckpts = pd.read_csv(manifest).fillna("")

accuracy = pd.read_csv(
    quality,
    index_col=0
)

require(len(ckpts) == 7, "Expected seven checkpoints")

require(
    set(ckpts.arm) == set(arms),
    "Arm mismatch"
)

require(
    ckpts.seed.astype(int).eq(0).all(),
    "Expected seed 0"
)

require(
    ckpts.part.astype(int).eq(1).all(),
    "Expected part 01"
)

require(
    ckpts.fold.eq("lodo_2023-05-25").all(),
    "Wrong benchmark fold"
)

require(
    set(accuracy.index) == set(arms),
    "Missing quality references"
)

print(
    accuracy.loc[
        arms,
        ["miou", "iou_weed", "cover_mae_pp", "count_mae"]
    ].round(4).to_string()
)

# ============================================================
# 6. Lock measurement order before benchmarking
# ============================================================

print("\n[5] LOCKED MEASUREMENT ORDER")

# Cyclic shifts spread each architecture across
# early, middle and late positions.

shifts = [0, 2, 5]

schedule = []

for round_id, shift in enumerate(shifts, 1):

    order = arms[shift:] + arms[:shift]

    require(
        len(set(order)) == 7,
        "Invalid round schedule"
    )

    print(
        f"Round {round_id}:",
        " -> ".join(order)
    )

    for position, arm in enumerate(order, 1):

        schedule.append({
            "round": round_id,
            "position": position,
            "arm": arm,
            "warmup": 30,
            "timed_runs": 100
        })

schedule = pd.DataFrame(schedule)

require(len(schedule) == 21, "Expected 21 arm-rounds")

require(
    schedule.groupby("arm").size().eq(3).all(),
    "Each arm requires three rounds"
)

require(
    schedule.timed_runs.sum() == 2100,
    "Expected 2100 timed forwards"
)

schedule_path = OUT / "E11_02_schedule.csv"

schedule.to_csv(
    schedule_path,
    index=False
)

# ============================================================
# 7. Save locked protocol
# ============================================================

protocol = {
    "experiment": "E11",
    "status": "LOCKED",
    "repository_revision": inv["repository_revision"],
    "arms": arms,
    "arm_configs": inv["arm_configs"],
    "device": "cuda:0",
    "runtime": runtime,
    "precision": "FP32",
    "batch_size": 1,
    "tta": "none",
    "input_shape": [1, 5, 600, 600],
    "input_path": str(locked_input),
    "input_sha256": sha(locked_input),
    "input_matches_E8": True,
    "original_E8_protocol_verified":
        protocol_path is not None,
    "E8_runtime_identical": False,
    "checkpoint_part": 1,
    "checkpoint_seed": 0,
    "checkpoint_fold": "lodo_2023-05-25",
    "checkpoint_manifest": str(manifest),
    "checkpoint_manifest_sha256": sha(manifest),
    "checkpoint_hashes": dict(
        zip(
            ckpts.arm,
            ckpts.checkpoint_sha256
        )
    ),
    "quality_reference": str(quality),
    "quality_reference_sha256": sha(quality),
    "quality_aggregation": "date_macro",
    "quality_seeds": 5,
    "quality_folds": 4,
    "model_loader": str(loader),
    "model_loader_sha256": sha(loader),
    "measurement": {
        "warmup_per_arm_round": 30,
        "timed_per_arm_round": 100,
        "rounds": 3,
        "total_timed_per_arm": 300,
        "total_timed_forwards": 2100,
        "total_warmup_forwards": 630,
        "timing_method": "synchronized_wall_time",
        "timer": "time.perf_counter_ns",
        "scope": "device-resident input to logits",
        "synchronize_before": True,
        "synchronize_after": True,
        "inference_mode": True,
        "model_eval": True,
        "include_host_to_device": False,
        "include_preprocessing": False,
        "include_postprocessing": False,
        "latency_statistics": [
            "median_ms",
            "p95_ms",
            "mean_ms"
        ],
        "fps_definition": "1000 / mean_latency_ms",
        "memory_statistics": [
            "peak_allocated_MiB",
            "peak_reserved_MiB"
        ]
    },
    "complexity": {
        "profiler": "torch.utils.flop_counter.FlopCounterMode",
        "mac_convention": "1 MAC = 2 FLOPs",
        "report_unsupported_operators": True,
        "report_counted_flops_only": True
    },
    "schedule_path": str(schedule_path),
    "schedule_sha256": sha(schedule_path),
    "interpretation": [
        "Primary benchmark comparisons use E11 same-session data.",
        "Historical E8 runtime differs from E11.",
        "Latency uses one representative checkpoint per architecture.",
        "Quality is aggregated over four folds and five seeds.",
        "Jetson results are not inferred from Tesla T4."
    ]
}

protocol_path_out = OUT / "E11_02_protocol.json"

serialized = json.dumps(
    protocol,
    indent=2,
    ensure_ascii=False
)

if protocol_path_out.exists():

    previous = json.loads(
        protocol_path_out.read_text()
    )

    require(
        previous == protocol,
        "Existing E11 protocol differs. Review before replacing."
    )

else:

    protocol_path_out.write_text(serialized)

protocol_sha = sha(protocol_path_out)

(OUT / "E11_02_protocol.sha256").write_text(
    f"{protocol_sha}  {protocol_path_out.name}\n"
)

# ============================================================
# 8. Final status
# ============================================================

print("\n" + "=" * 76)

print("GPU:", gpu)
print("Arms:", len(arms))
print("Input:", x.shape)
print("Precision: FP32")
print("Batch size: 1")
print("TTA: none")
print("Warm-up forwards: 630")
print("Timed forwards: 2100")
print("E8 input SHA matched: True")

print(
    "Historical E8 protocol verified:",
    protocol_path is not None
)

print("Protocol:", protocol_path_out)
print("Protocol SHA-256:", protocol_sha)

print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E11.02 PROTOCOL PASS"
    " | 7 arms"
    " | locked E8 input"
    " | 2100 timed forwards planned"
)