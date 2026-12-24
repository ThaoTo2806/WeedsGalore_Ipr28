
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
OUT = WORK / "e11_checks/E11_03_smoke"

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
print("E11.03 | SEVEN-ARM MODEL SMOKE TEST")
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

results = []

print("\n[6] STRICT LOAD AND FORWARD")
print("-" * 76)

for i, arm in enumerate(ARMS, 1):

    t0 = time.perf_counter()

    row = next(
        df.loc[df.arm.eq(arm)].itertuples(index=False)
    )

    print(f"\n[{i}/7] START {arm}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    checkpoint = Path(row.checkpoint)

    require(
        checkpoint.is_file(),
        f"Missing checkpoint: {checkpoint}"
    )

    expected_sha = protocol["checkpoint_hashes"][arm]

    require(
        row.checkpoint_sha256 == expected_sha,
        f"{arm}: manifest SHA mismatch"
    )

    if not str(getattr(row, "member", "")).strip():
        require(
            sha(checkpoint) == expected_sha,
            f"{arm}: physical checkpoint SHA mismatch"
        )
    else:
        import zipfile

        with zipfile.ZipFile(checkpoint) as z:
            with z.open(row.member) as f:
                actual = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()

        require(
            actual == expected_sha,
            f"{arm}: archived checkpoint SHA mismatch"
        )

    model, flags, config_path = replay.get_model(
        row, device
    )

    model.eval()

    require(not model.training, f"{arm}: model in train mode")

    require(
        flags.get("llr_source") == EXPECTED_SOURCE[arm],
        f"{arm}: incorrect LLR source"
    )

    require(
        all(
            p.dtype == torch.float32
            for p in model.parameters()
            if p.is_floating_point()
        ),
        f"{arm}: non-FP32 parameter"
    )

    require(
        all(p.device == device for p in model.parameters()),
        f"{arm}: unexpected device"
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    require(
        total_params == EXPECTED_PARAMS[arm],
        f"{arm}: params {total_params} "
        f"!= {EXPECTED_PARAMS[arm]}"
    )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):
            logits = model(x)

        require(
            isinstance(logits, torch.Tensor),
            f"{arm}: output type {type(logits)}"
        )

        require(
            tuple(logits.shape) == (1, 3, 600, 600),
            f"{arm}: unexpected shape {logits.shape}"
        )

        require(
            logits.dtype == torch.float32,
            f"{arm}: unexpected output dtype"
        )

        require(
            logits.device == device,
            f"{arm}: logits not on cuda:0"
        )

        require(
            torch.isfinite(logits).all().item(),
            f"{arm}: NaN or Inf"
        )

        require(
            torch.equal(x, x_original),
            f"{arm}: input modified in-place"
        )

        require(
            not torch.backends.cuda.matmul.allow_tf32
            and not torch.backends.cudnn.allow_tf32,
            f"{arm}: TF32 setting changed"
        )

        torch.cuda.synchronize(device)

        logit_min = float(logits.min().item())
        logit_max = float(logits.max().item())
        logit_mean = float(logits.mean().item())

        output_sha = hashlib.sha256(
            logits.detach().cpu()
            .contiguous().numpy().tobytes()
        ).hexdigest()

    elapsed = time.perf_counter() - t0

    results.append({
        "arm": arm,
        "fold": row.fold,
        "seed": int(row.seed),
        "llr_source": flags.get("llr_source"),
        "checkpoint_sha256": expected_sha,
        "config_path": str(config_path),
        "config_sha256": sha(config_path),
        "strict_load": True,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "input_shape": str(tuple(x.shape)),
        "output_shape": str(tuple(logits.shape)),
        "output_dtype": str(logits.dtype),
        "finite": True,
        "logit_min": logit_min,
        "logit_max": logit_max,
        "logit_mean": logit_mean,
        "output_sha256": output_sha,
        "elapsed_s": elapsed,
    })

    print(
        f"PASS {arm:16s} | "
        f"LLR={str(flags.get('llr_source')):14s} | "
        f"{total_params:,} params | "
        f"FP32 finite | {elapsed:.1f}s",
        flush=True
    )

    del logits, model

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

# ------------------------------------------------------------
# 7. Summary and evidence
# ------------------------------------------------------------

result = pd.DataFrame(results)

require(len(result) == 7, "Incomplete smoke test")
require(result.strict_load.all(), "Strict load failed")
require(result.finite.all(), "Non-finite logits")

summary_path = OUT / "E11_03_smoke_summary.csv"

result.to_csv(summary_path, index=False)

print("\n" + "=" * 76)
print("SEVEN-ARM SMOKE SUMMARY")
print("=" * 76)

print(
    result[[
        "arm",
        "llr_source",
        "total_params",
        "trainable_params",
        "logit_min",
        "logit_max",
        "finite"
    ]].round(4).to_string(index=False)
)

report = {
    "status": "PASS",
    "experiment": "E11.03",
    "protocol": str(PROTOCOL),
    "protocol_sha256": sha(PROTOCOL),
    "input_sha256": sha(input_path),
    "model_loader_sha256": sha(loader),
    "device": str(device),
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "precision": "FP32",
    "batch_size": 1,
    "tta": "none",
    "matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
    "precision_note": (
        "Both TF32 flags disabled explicitly "
        "to follow the historical E8 measurement settings."
    ),
    "arms": ARMS,
    "verified_models": len(result),
    "strict_loads": int(result.strict_load.sum()),
    "finite_outputs": int(result.finite.sum()),
    "summary": str(summary_path),
    "summary_sha256": sha(summary_path),
    "script_sha256": sha(__file__),
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / "E11_03_PASS.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nSummary:", summary_path)
print("Report:", report_path)
print(f"Elapsed: {report['elapsed_s']:.1f} s")

print(
    "E11.03 SMOKE PASS | "
    "7 strict loads | "
    "7 finite FP32 logits | "
    "cuda:0"
)
