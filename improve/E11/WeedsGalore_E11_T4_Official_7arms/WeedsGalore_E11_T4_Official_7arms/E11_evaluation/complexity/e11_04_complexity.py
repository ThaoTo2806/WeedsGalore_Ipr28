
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
OUT = WORK / "E11_evaluation/complexity"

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
print("E11.04 | SEVEN-ARM COMPUTATIONAL COMPLEXITY")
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



from collections import Counter
from torch.utils.flop_counter import FlopCounterMode
from torch.utils._python_dispatch import TorchDispatchMode

SMOKE = WORK / "e11_checks/E11_03_smoke"

smoke_report = json.loads(
    (SMOKE / "E11_03_PASS.json").read_text(
        encoding="utf-8"
    )
)

require(smoke_report["status"] == "PASS", "E11.03 not passed")

smoke_df = pd.read_csv(
    smoke_report["summary"]
).set_index("arm")

require(
    sha(smoke_report["summary"])
    == smoke_report["summary_sha256"],
    "E11.03 summary checksum mismatch"
)

# ------------------------------------------------------------
# Operator observation
# ------------------------------------------------------------

def op_name(op):
    packet = getattr(op, "_overloadpacket", op)
    return str(packet)

class OperatorObserver(TorchDispatchMode):

    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(
        self,
        func,
        types,
        args=(),
        kwargs=None
    ):
        self.calls[op_name(func)] += 1
        return func(*args, **(kwargs or {}))

# Only FLOPs associated with matrix products and convolution
# are converted to MACs using 2 FLOPs per MAC.

MAC_OPS = {
    "aten.mm",
    "aten.bmm",
    "aten.addmm",
    "aten.baddbmm",
    "aten.matmul",
    "aten.convolution",
    "aten._convolution",
    "aten.conv1d",
    "aten.conv2d",
    "aten.conv3d",
    "aten.linear",
}

def is_mac_op(name):

    if name in MAC_OPS:
        return True

    # PyTorch attention formulas estimate QK and AV products.
    attention_ops = (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
    )

    return any(
        name == "aten." + item
        for item in attention_ops
    )

def classify_operator(name):

    if is_mac_op(name):
        return "matrix_or_convolution"

    if any(k in name for k in [
        "upsample", "interpolate"
    ]):
        return "interpolation"

    if any(k in name for k in [
        "batch_norm", "layer_norm", "group_norm"
    ]):
        return "normalization"

    if any(k in name for k in [
        "relu", "gelu", "silu", "sigmoid", "softmax"
    ]):
        return "activation_or_softmax"

    if any(k in name for k in [
        "pool", "mean", "sum", "amax"
    ]):
        return "pooling_or_reduction"

    if any(k in name for k in [
        "view", "reshape", "permute", "transpose",
        "slice", "select", "cat", "clone", "copy",
        "contiguous", "expand", "split", "detach",
        "empty", "as_strided", "unsqueeze", "squeeze"
    ]):
        return "layout_or_memory"

    return "other"

# ------------------------------------------------------------
# Historical E8 references
# ------------------------------------------------------------

E8_GMAC = {
    "no_llr": 31.8529,
    "raw_msi": 50.4246,
}

E8_GFLOP = {
    "no_llr": 63.7059,
    "raw_msi": 100.8492,
}

results = []
operator_rows = []
e8_comparisons = []

print("\n[6] COMPLEXITY PROFILING")
print("=" * 76)
print("Profiler: torch.utils.flop_counter.FlopCounterMode")
print("Convention: 1 MAC = 2 FLOPs")
print("Scope: one FP32 forward, batch=1, TTA=none")
print("Input:", tuple(x.shape))
print("=" * 76)

for i, arm in enumerate(ARMS, 1):

    t0 = time.perf_counter()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    row = next(
        df.loc[df.arm.eq(arm)].itertuples(index=False)
    )

    require(
        row.checkpoint_sha256
        == protocol["checkpoint_hashes"][arm],
        f"{arm}: checkpoint reference mismatch"
    )

    checkpoint = Path(row.checkpoint)

    if not str(getattr(row, "member", "")).strip():

        actual_sha = sha(checkpoint)

    else:

        import zipfile

        with zipfile.ZipFile(checkpoint) as z:
            with z.open(row.member) as f:
                actual_sha = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()

    require(
        actual_sha == protocol["checkpoint_hashes"][arm],
        f"{arm}: checkpoint checksum mismatch"
    )

    model, flags, config_path = replay.get_model(
        row, device
    )

    model.eval()

    require(
        flags.get("llr_source") == EXPECTED_SOURCE[arm],
        f"{arm}: incorrect LLR source"
    )

    params = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    require(
        params == EXPECTED_PARAMS[arm]
        and params == int(smoke_df.loc[arm, "total_params"]),
        f"{arm}: parameter mismatch"
    )

    require(
        not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "TF32 must remain disabled"
    )

    with torch.inference_mode():

        # Warm-up outside profiling.
        _warm = model(x)
        torch.cuda.synchronize(device)
        del _warm

        # Pass 1: FLOP counting.
        counter = FlopCounterMode(display=False)

        with counter:
            logits = model(x)

        torch.cuda.synchronize(device)

        require(
            tuple(logits.shape) == (1, 3, 600, 600),
            f"{arm}: invalid logits"
        )

        require(
            logits.dtype == torch.float32,
            f"{arm}: non-FP32 output"
        )

        require(
            torch.isfinite(logits).all().item(),
            f"{arm}: non-finite output"
        )

        total_flops = int(counter.get_total_flops())

        require(
            total_flops > 0,
            f"{arm}: no FLOPs counted"
        )

        counts = counter.get_flop_counts()

        require(
            "Global" in counts,
            f"{arm}: missing Global FLOP counts"
        )

        counted = Counter()

        for op, value in counts["Global"].items():
            counted[op_name(op)] += int(value)

        require(
            sum(counted.values()) == total_flops,
            f"{arm}: FLOP breakdown mismatch"
        )

        # Pass 2: independent operator observation.
        observer = OperatorObserver()

        with observer:
            observed_logits = model(x)

        torch.cuda.synchronize(device)

        require(
            torch.allclose(
                logits,
                observed_logits,
                rtol=1e-4,
                atol=1e-5
            ),
            f"{arm}: profiling forward mismatch"
        )

        require(
            torch.equal(x, x_original),
            f"{arm}: input modified"
        )

    mac_flops = sum(
        value for name, value in counted.items()
        if is_mac_op(name)
    )

    outside_flops = total_flops - mac_flops

    require(
        mac_flops > 0,
        f"{arm}: MAC classification failed"
    )

    gmacs = mac_flops / 2e9
    gflops = total_flops / 1e9

    observed_names = set(observer.calls)
    counted_names = {
        name for name, value in counted.items()
        if value > 0
    }

    uncounted_names = observed_names - counted_names

    for name in sorted(observed_names | counted_names):

        operator_rows.append({
            "arm": arm,
            "operator": name,
            "category": classify_operator(name),
            "observed_calls": int(
                observer.calls.get(name, 0)
            ),
            "counted_flops": int(counted.get(name, 0)),
            "counted_gflops": (
                counted.get(name, 0) / 1e9
            ),
            "positive_flop_count": (
                counted.get(name, 0) > 0
            ),
            "included_in_mac_conversion": (
                is_mac_op(name)
                and counted.get(name, 0) > 0
            ),
            "observed_without_positive_flops": (
                name in uncounted_names
            ),
        })

    elapsed = time.perf_counter() - t0

    results.append({
        "arm": arm,
        "llr_source": flags.get("llr_source"),
        "checkpoint_sha256": actual_sha,
        "total_params": params,
        "trainable_params": trainable,
        "params_M": params / 1e6,
        "counted_flops": total_flops,
        "counted_gflops": gflops,
        "mac_based_gmacs": gmacs,
        "counted_gflops_outside_mac_conversion":
            outside_flops / 1e9,
        "observed_op_types": len(observed_names),
        "positive_flop_op_types": len(counted_names),
        "observed_types_without_positive_flops":
            len(uncounted_names),
        "elapsed_s": elapsed,
    })

    if arm in E8_GMAC:

        delta_gmac = gmacs - E8_GMAC[arm]
        delta_gflop = gflops - E8_GFLOP[arm]

        e8_comparisons.append({
            "arm": arm,
            "E8_gmacs": E8_GMAC[arm],
            "E11_gmacs": gmacs,
            "delta_gmacs": delta_gmac,
            "E8_counted_gflops": E8_GFLOP[arm],
            "E11_counted_gflops": gflops,
            "delta_gflops": delta_gflop,
            "within_0_001": (
                abs(delta_gmac) <= 0.001
                and abs(delta_gflop) <= 0.001
            ),
        })

    print(
        f"[{i}/7] PASS {arm:16s} | "
        f"{params:,} params | "
        f"{gmacs:.4f} GMACs | "
        f"{gflops:.4f} counted GFLOPs | "
        f"{elapsed:.1f}s",
        flush=True
    )

    del logits, observed_logits
    del model, observer, counter

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

# ------------------------------------------------------------
# 7. Summary
# ------------------------------------------------------------

summary = pd.DataFrame(results)
operators = pd.DataFrame(operator_rows)
historical = pd.DataFrame(e8_comparisons)

require(len(summary) == 7, "Incomplete complexity results")

require(
    summary.arm.nunique() == 7,
    "Missing arm"
)

require(
    (summary.counted_gflops > 0).all(),
    "Invalid GFLOPs"
)

print("\n" + "=" * 76)
print("[7] COMPUTATIONAL COMPLEXITY")
print("=" * 76)

print(
    summary[[
        "arm",
        "total_params",
        "params_M",
        "mac_based_gmacs",
        "counted_gflops",
        "counted_gflops_outside_mac_conversion",
    ]].round(6).to_string(index=False)
)

print("\n[8] OPERATOR COVERAGE")

print(
    summary[[
        "arm",
        "observed_op_types",
        "positive_flop_op_types",
        "observed_types_without_positive_flops"
    ]].to_string(index=False)
)

print("\nOperators with positive FLOP counts:")

print(
    operators.loc[
        operators.positive_flop_count,
        ["operator", "category"]
    ].drop_duplicates()
    .sort_values("operator")
    .to_string(index=False)
)

print("\nObserved operators without positive FLOP counts:")

uncounted = operators.loc[
    operators.observed_without_positive_flops
].copy()

if len(uncounted):

    print(
        uncounted.groupby(
            ["operator", "category"],
            as_index=False
        ).agg(
            arms=("arm", "nunique"),
            total_calls=("observed_calls", "sum")
        ).to_string(index=False)
    )

# ------------------------------------------------------------
# 9. Pairwise computational contrasts
# ------------------------------------------------------------

pairs = [
    ("raw_msi", "no_llr"),
    ("f1", "no_llr"),
    ("encoder_h2", "no_llr"),
    ("raw_rgb", "no_llr"),
    ("raw_rgb_nir", "no_llr"),
    ("raw_rgb_re", "no_llr"),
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
        "delta_params": int(
            a.total_params - b.total_params
        ),
        "delta_params_pct": 100 * (
            a.total_params / b.total_params - 1
        ),
        "delta_gmacs": (
            a.mac_based_gmacs - b.mac_based_gmacs
        ),
        "delta_gmacs_pct": 100 * (
            a.mac_based_gmacs
            / b.mac_based_gmacs - 1
        ),
        "delta_counted_gflops": (
            a.counted_gflops - b.counted_gflops
        ),
    })

contrasts = pd.DataFrame(contrasts)

print("\n[9] COMPUTATIONAL CONTRASTS")
print("Negative delta = lower computational cost")

print(
    contrasts.round(5).to_string(index=False)
)

print("\n[10] HISTORICAL E8 CROSS-CHECK")

print(
    historical.round(7).to_string(index=False)
)

historical_match = bool(
    historical["within_0_001"].all()
)

if historical_match:
    print("PASS E8 complexity reproduced within tolerance")
else:
    print("WARNING: E8 complexity requires investigation")

# ------------------------------------------------------------
# 11. Export evidence
# ------------------------------------------------------------

files = {
    "summary": (
        OUT / "E11_04_complexity_summary.csv",
        summary
    ),
    "operators": (
        OUT / "E11_04_operator_breakdown.csv",
        operators
    ),
    "uncounted": (
        OUT / "E11_04_uncounted_operators.csv",
        uncounted
    ),
    "contrasts": (
        OUT / "E11_04_complexity_contrasts.csv",
        contrasts
    ),
    "historical": (
        OUT / "E11_04_E8_crosscheck.csv",
        historical
    ),
}

outputs = {}

for key, (path, data) in files.items():

    data.to_csv(path, index=False)

    outputs[key] = {
        "path": str(path),
        "sha256": sha(path),
        "rows": len(data),
    }

convention = {
    "profiler": "torch.utils.flop_counter.FlopCounterMode",
    "scope": "One model forward from input to logits",
    "batch_size": 1,
    "input_shape": [1, 5, 600, 600],
    "precision": "FP32",
    "tta": "none",
    "tf32": False,
    "mac_convention": "1 MAC = 2 FLOPs",
    "gmac_divisor": 1e9,
    "gflop_divisor": 1e9,
    "operator_observation": (
        "Independent TorchDispatchMode forward"
    ),
    "limitation": (
        "Reported GFLOPs include operations supported by "
        "the profiler. Operators without positive counts "
        "are listed separately. These values are not "
        "claimed to represent exhaustive arithmetic FLOPs."
    ),
}

convention_path = OUT / "E11_04_flop_convention.json"

convention_path.write_text(
    json.dumps(convention, indent=2),
    encoding="utf-8"
)

outputs["convention"] = {
    "path": str(convention_path),
    "sha256": sha(convention_path),
}

report = {
    "status": (
        "PASS" if historical_match
        else "REVIEW_REQUIRED"
    ),
    "experiment": "E11.04",
    "protocol_sha256": sha(PROTOCOL),
    "smoke_report_sha256": sha(
        SMOKE / "E11_03_PASS.json"
    ),
    "script_sha256": sha(__file__),
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "arms": ARMS,
    "models": len(summary),
    "E8_complexity_match": historical_match,
    "convention": convention,
    "outputs": outputs,
    "elapsed_s": time.perf_counter() - START,
}

report_path = OUT / (
    "E11_04_PASS.json"
    if historical_match
    else "E11_04_REVIEW.json"
)

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 76)
print("Output:", OUT)
print("Report:", report_path)
print(f"Elapsed: {report['elapsed_s']:.1f} s")

if historical_match:

    print(
        "E11.04 COMPLEXITY PASS | "
        "7 arms | counted FLOPs | "
        "operator coverage | E8 cross-check"
    )

else:

    print(
        "E11.04 REVIEW REQUIRED | "
        "Historical complexity mismatch"
    )
