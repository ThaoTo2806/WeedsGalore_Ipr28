# ============================================================
# E11.01 | BENCHMARK INVENTORY
# Seven E1 configurations on Tesla T4
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
import subprocess
import sys
import time
import torch
import zipfile
import platform
import ast

t0 = time.time()

W = Path("/kaggle/working")
R = W / "WeedsGalore_Ipr28"

OUT = W / "e11_checks/E11_01_inventory"
OUT.mkdir(parents=True, exist_ok=True)

E9_MANIFEST = (
    W / "e9_checks/E9_02_checkpoints"
    / "E9_02_verified_checkpoints.csv"
)

E9_REPLAY = (
    W / "e9_checks/E9_04_smoke"
    / "e9_replay.py"
)

E10 = W / "E10_evaluation"

print("=" * 76)
print("E11.01 | BENCHMARK INVENTORY")
print("=" * 76)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def sha_stream(stream):

    h = hashlib.sha256()

    for block in iter(
        lambda: stream.read(1024 * 1024),
        b""
    ):
        h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Repository and GPU
# ============================================================

print("\n[1] ENVIRONMENT")

require(R.exists(), "Repository missing")

revision = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=R,
    text=True
).strip()

changes = subprocess.check_output(
    ["git", "status", "--short",
     "--untracked-files=no"],
    cwd=R,
    text=True
).strip()

print("Repository:", R)
print("Revision:", revision)
print("Tracked changes:", changes or "(clean)")

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())

print("CUDA available:", torch.cuda.is_available())

require(
    torch.cuda.is_available(),
    "GPU is unavailable"
)

gpus = []

for i in range(torch.cuda.device_count()):

    prop = torch.cuda.get_device_properties(i)

    item = {
        "index": i,
        "name": prop.name,
        "memory_GiB": round(
            prop.total_memory / 1024**3, 3
        ),
        "compute_capability": (
            f"{prop.major}.{prop.minor}"
        )
    }

    gpus.append(item)

    print(
        f"GPU {i}: {prop.name}"
        f" | {item['memory_GiB']} GiB"
        f" | CC {item['compute_capability']}"
    )

require(
    "T4" in gpus[0]["name"],
    "Expected Tesla T4 on cuda:0"
)

query = (
    "index,name,driver_version,"
    "memory.total,memory.used,"
    "temperature.gpu,pstate,"
    "power.draw,power.limit,"
    "clocks.sm,clocks.mem"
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

print("\nGPU TELEMETRY")
print(telemetry.stdout or telemetry.stderr)

print(
    "cuDNN benchmark:",
    torch.backends.cudnn.benchmark
)

print(
    "cuDNN deterministic:",
    torch.backends.cudnn.deterministic
)

print(
    "Matmul TF32:",
    torch.backends.cuda.matmul.allow_tf32
)

print(
    "cuDNN TF32:",
    torch.backends.cudnn.allow_tf32
)

# ============================================================
# 2. Read verified E1 checkpoints
# ============================================================

print("\n[2] E1 CHECKPOINT INVENTORY")

require(
    E9_MANIFEST.exists(),
    "Missing E9 checkpoint manifest"
)

EXPECTED_E9_SHA = (
    "390585ec88988ab81c24a83782ab55b"
    "0878d3b26c7fe9f9f2cbb531d6090b162"
)

require(
    sha(E9_MANIFEST) == EXPECTED_E9_SHA,
    "E9 checkpoint manifest SHA mismatch"
)

manifest = pd.read_csv(
    E9_MANIFEST
).fillna("")

print("Manifest columns:", list(manifest.columns))

require(
    len(manifest) == 140,
    "Expected 140 E1 checkpoints"
)

arms = [
    "no_llr",
    "f1",
    "encoder_h2",
    "raw_rgb",
    "raw_rgb_nir",
    "raw_rgb_re",
    "raw_msi"
]

selected = manifest[
    manifest.arm.isin(arms)
    & (manifest.part.astype(int) == 1)
    & (manifest.seed.astype(int) == 0)
    & (manifest.fold == "lodo_2023-05-25")
].copy()

require(
    len(selected) == 7,
    "Expected seven part-01 checkpoints"
)

require(
    set(selected.arm) == set(arms),
    "Incomplete benchmark arms"
)

print("\nSelected checkpoint coverage:")

print(
    selected[[
        "arm",
        "part",
        "fold",
        "seed"
    ]].to_string(index=False)
)

# ============================================================
# 3. Reverify physical checkpoint hashes
# ============================================================

print("\n[3] PHYSICAL CHECKPOINT VERIFICATION")

verified = []

for arm in arms:

    row = selected[
        selected.arm == arm
    ].iloc[0]

    p = Path(row["checkpoint"])

    require(
        p.exists(),
        f"Missing checkpoint: {p}"
    )

    member = str(row.get("member", "")).strip()

    if member and zipfile.is_zipfile(p):

        with zipfile.ZipFile(p) as z:

            with z.open(member) as stream:
                actual = sha_stream(stream)

    else:
        actual = sha(p)

    expected = str(row["checkpoint_sha256"])

    require(
        actual == expected,
        f"Checkpoint SHA mismatch: {arm}"
    )

    verified.append(row.to_dict())

    print(
        f"PASS {arm:16s}"
        f" | SHA {actual[:12]}"
        f" | {p.name}"
    )

verified_df = pd.DataFrame(verified)

verified_file = OUT / "E11_01_verified_checkpoints.csv"

verified_df.to_csv(
    verified_file,
    index=False
)

# ============================================================
# 4. Model definitions
# ============================================================

print("\n[4] MODEL CONFIGURATIONS")

config_path = R / "configs/lodo_q2.json"

config = json.loads(config_path.read_text())

arm_configs = {}

for arm in arms:

    require(
        arm in config["arms"],
        f"Missing arm: {arm}"
    )

    arm_configs[arm] = config["arms"][arm]

    print(
        f"{arm:16s} | "
        f"{json.dumps(arm_configs[arm])}"
    )

# ============================================================
# 5. Locate E8 protocol and input
# ============================================================

print("\n[5] E8 PROTOCOL AND INPUT INVENTORY")

expected_input_sha = (
    "0fd9c89979c3d9b145502038680f819b"
    "fafe380bd8edcd5392f4d29ef1bde2ae"
)

expected_protocol_sha = (
    "572d26481b27d344d19c31f42a2aad97"
    "c05728cce814e99c9e48a18f603fe1a3"
)

expected_kit_sha = (
    "44b2d9c67b000af784fed989565697ea"
    "604704132fe32c9033772f3b6df76117"
)

roots = []

for p in [
    R / "improve/E8",
    W / "e8_checks",
    W / "E8_evaluation",
    W / "e8_supplement"
]:

    if p.exists():
        roots.append(p)

dataset_root = Path("/kaggle/input/datasets")

if dataset_root.exists():

    for p in dataset_root.glob("*/*"):

        if (
            p.is_dir()
            and "e8" in p.name.lower()
        ):
            roots.append(p)

for p in Path("/kaggle/input").glob("*"):

    if p.is_dir() and "e8" in p.name.lower():
        roots.append(p)

roots = list(dict.fromkeys(roots))

print("E8 search roots:")

for p in roots:
    print(" ", p)

inputs = []
protocols = []
timing_files = []
kit_archives = []
source_files = []

for root in roots:

    for p in root.rglob("*"):

        if not p.is_file():
            continue

        name = p.name.lower()

        if (
            name == "input.npy"
            or (
                "input" in name
                and p.suffix == ".npy"
            )
        ):

            digest = sha(p)

            item = {
                "path": str(p),
                "sha256": digest,
                "matched": digest == expected_input_sha
            }

            inputs.append(item)

        elif (
            "protocol" in name
            and p.suffix == ".json"
        ):

            digest = sha(p)

            protocols.append({
                "path": str(p),
                "sha256": digest,
                "matched": digest == expected_protocol_sha
            })

        elif (
            p.suffix == ".csv"
            and (
                "summary" in name
                or "timing" in name
                or "latency" in name
                or "pareto" in name
            )
        ):

            timing_files.append(str(p))

        elif (
            p.suffix == ".zip"
            and "kit" in name
        ):

            kit_archives.append(str(p))

        elif (
            p.suffix == ".py"
            and (
                "timing" in name
                or "benchmark" in name
                or "jetson" in name
            )
        ):

            source_files.append(str(p))

print("\nInput candidates:", len(inputs))

for x in inputs:
    print(
        "MATCH" if x["matched"] else "OTHER",
        "|", x["path"]
    )

print("\nProtocol candidates:", len(protocols))

for x in protocols:

    print(
        "MATCH" if x["matched"] else "OTHER",
        "|", x["path"]
    )

    try:

        content = json.loads(
            Path(x["path"]).read_text()
        )

        print("Protocol keys:", list(content.keys()))

        for k, v in content.items():

            if any(token in k.lower() for token in [
                "timing",
                "benchmark",
                "warm",
                "precision",
                "round",
                "repeat",
                "input",
                "device",
                "runtime"
            ]):

                print(
                    f"  {k}:",
                    json.dumps(v, default=str)[:1200]
                )

    except Exception as exc:
        print("Protocol read issue:", exc)

print("\nTiming CSV candidates:", len(timing_files))

for p in timing_files[:15]:
    print(" ", p)

print("\nBenchmark source files:", len(source_files))

for p in source_files[:10]:
    print(" ", p)

# ============================================================
# 6. Recover locked E8 input from ZIP if available
# ============================================================

print("\n[6] E8 KIT ARCHIVES")

recovered_inputs = []

for filename in kit_archives:

    p = Path(filename)

    print("Archive:", p)

    digest = sha(p)

    print("Official kit SHA matched:", digest == expected_kit_sha)

    if digest != expected_kit_sha:
        continue

    with zipfile.ZipFile(p) as z:

        for member in z.namelist():

            if not member.lower().endswith("input.npy"):
                continue

            data = z.read(member)

            h = hashlib.sha256(data).hexdigest()

            if h == expected_input_sha:

                dest = OUT / "E11_recovered_E8_input.npy"

                dest.write_bytes(data)

                recovered_inputs.append(str(dest))

                inputs.append({
                    "path": str(dest),
                    "sha256": h,
                    "matched": True
                })

                print("PASS recovered E8 locked input")

matched_inputs = [
    x for x in inputs if x["matched"]
]

if matched_inputs:

    x = np.load(
        matched_inputs[0]["path"],
        allow_pickle=False
    )

    require(
        x.shape == (1, 5, 600, 600),
        "Wrong benchmark input shape"
    )

    require(
        x.dtype == np.float32,
        "Wrong benchmark input dtype"
    )

    require(
        np.isfinite(x).all(),
        "Non-finite benchmark input"
    )

    print(
        "\nPASS locked E8 input",
        x.shape,
        x.dtype
    )

else:

    print(
        "\nPENDING: Original E8 input not located."
    )

    print(
        "Previous input SHA:",
        expected_input_sha
    )

# ============================================================
# 7. Verify E10 accuracy and agricultural evidence
# ============================================================

print("\n[7] E10 QUALITY REFERENCES")

stat_folder = E10 / "paired_statistics"

stat_report = json.loads(
    (stat_folder / "E10_04_PASS.json").read_text()
)

for filename, expected in stat_report["outputs"].items():

    p = stat_folder / filename

    require(
        p.exists() and sha(p) == expected,
        f"E10 SHA mismatch: {filename}"
    )

quality = pd.read_csv(
    stat_folder / "E10_04_individual_ci.csv"
)

quality = quality[
    quality.aggregation == "date_macro"
].copy()

quality_table = quality.pivot(
    index="arm",
    columns="metric",
    values="mean"
).reindex(arms)

require(
    np.isfinite(
        quality_table.to_numpy()
    ).all(),
    "Missing accuracy values"
)

print(
    quality_table[[
        "miou",
        "iou_weed",
        "cover_mae_pp",
        "count_mae"
    ]].round(4).to_string()
)

quality_path = OUT / "E11_01_quality_reference.csv"

quality_table.to_csv(quality_path)

print("\nPASS seven date-macro quality references")

# ============================================================
# 8. Inspect the verified E9 loader
# ============================================================

print("\n[8] MODEL LOADER REFERENCES")

require(E9_REPLAY.exists(), "Missing E9 replay script")

source = E9_REPLAY.read_text()

tree = ast.parse(source)

for node in tree.body:

    if (
        isinstance(node, ast.FunctionDef)
        and node.name == "get_model"
    ):

        print(
            ast.get_source_segment(
                source, node
            )[:4500]
        )

# ============================================================
# 9. Profiler availability
# ============================================================

print("\n[9] PROFILER AVAILABILITY")

try:

    from torch.utils.flop_counter import FlopCounterMode

    profiler_available = True

    print("PASS torch.utils.flop_counter.FlopCounterMode")

except Exception as exc:

    profiler_available = False
    print("Profiler unavailable:", exc)

try:

    import transformers

    transformers_version = transformers.__version__

except Exception:

    transformers_version = None

print("Transformers:", transformers_version)

# ============================================================
# 10. Save inventory
# ============================================================

report = {
    "status": (
        "READY"
        if matched_inputs and profiler_available
        else "INVENTORY_COMPLETE"
    ),
    "repository_revision": revision,
    "arms": arms,
    "arm_configs": arm_configs,
    "selected_part": 1,
    "selected_fold": "lodo_2023-05-25",
    "selected_seed": 0,
    "verified_checkpoints": len(verified),
    "checkpoint_manifest": str(verified_file),
    "checkpoint_manifest_sha256": sha(verified_file),
    "quality_reference": str(quality_path),
    "quality_reference_sha256": sha(quality_path),
    "e9_replay": str(E9_REPLAY),
    "e9_replay_sha256": sha(E9_REPLAY),
    "gpus": gpus,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "transformers": transformers_version,
    "E8_expected_input_sha256": expected_input_sha,
    "E8_input_found": bool(matched_inputs),
    "E8_input_candidates": inputs,
    "E8_protocol_candidates": protocols,
    "E8_timing_files": timing_files,
    "E8_source_files": source_files,
    "E8_kit_archives": kit_archives,
    "profiler_available": profiler_available,
    "elapsed_seconds": time.time() - t0
}

report_path = OUT / "E11_01_inventory.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        default=str
    )
)

print("\n" + "=" * 76)

print("GPU:", gpus[0]["name"])
print("Verified checkpoints:", len(verified), "/ 7")
print("Quality references:", len(quality_table), "/ 7")
print("E8 locked input:", bool(matched_inputs))
print("Profiler available:", profiler_available)

print("Report:", report_path)

print(f"Elapsed: {time.time()-t0:.1f} s")

print(
    "E11.01 INVENTORY COMPLETE"
    " | 7 configurations"
    " | benchmark readiness checked"
)