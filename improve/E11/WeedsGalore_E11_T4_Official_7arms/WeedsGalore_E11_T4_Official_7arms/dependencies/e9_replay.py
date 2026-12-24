
from pathlib import Path
import sys
import os
import gc
import time
import json
import hashlib
import argparse
import zipfile
import io

import numpy as np
import pandas as pd
import torch

WORK = Path("/kaggle/working")
REPO = WORK / "WeedsGalore_Ipr28"
SRC = REPO / "src"

DATASET = WORK / "weedsgalore-dataset"

E1_ROOT = (
    REPO / "improve"
    / "WeedsGalore_E1_LODO_Official_140runs"
)

CHECKS = WORK / "e9_checks"

MANIFEST = (
    CHECKS / "E9_02_checkpoints"
    / "E9_02_verified_checkpoints.csv"
)

PROTOCOL = (
    CHECKS / "E9_03_protocol"
    / "E9_03_protocol.json"
)

REFERENCES = (
    CHECKS / "E9_03_protocol"
    / "E9_03_per_image_references.csv"
)

OUT = CHECKS / "E9_04_smoke"

EXPECTED_PROTOCOL_SHA = (
    "01b9beca67ce41f5570f0a7bb0a66297363eb94a616b48106a3ec9fd2147f95f"
)

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "scripts"))

from datasets import WeedsGaloreDataset
from eval_lodo import build_net, core


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def load_weights(row):

    path = Path(row.checkpoint)

    if row.member:

        with zipfile.ZipFile(path) as z:
            payload = z.read(row.member)

        actual = hashlib.sha256(payload).hexdigest()

        require(
            actual == row.checkpoint_sha256,
            f"Archived checkpoint SHA mismatch: {path}"
        )

        source = io.BytesIO(payload)

    else:

        require(
            sha(path) == row.checkpoint_sha256,
            f"Checkpoint SHA mismatch: {path}"
        )

        source = path

    state = torch.load(
        source,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(state, dict):
        for key in [
            "state_dict",
            "model_state_dict",
            "model",
            "net",
        ]:
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    require(
        isinstance(state, dict) and len(state) > 0,
        "Invalid checkpoint structure"
    )

    if all(k.startswith("module.") for k in state):
        state = {
            k[len("module."):]: v
            for k, v in state.items()
        }

    return state


def get_model(row, device):

    config_path = (
        E1_ROOT / "training_metadata"
        / row.arm / row.fold
        / f"seed{row.seed}"
        / "run_config.json"
    )

    require(
        config_path.is_file(),
        f"Missing configuration: {config_path}"
    )

    run = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    flags = dict(run["flags"])

    require(
        run["fold_id"] == row.fold,
        "Training fold mismatch"
    )

    if "seed" in flags:
        require(
            int(flags["seed"]) == int(row.seed),
            "Training seed mismatch"
        )

    require(
        flags["backbone"] == "b2",
        "Expected MiT-B2"
    )

    require(
        flags["in_channels"] == 5
        and flags["num_classes"] == 3,
        "Unexpected input/output configuration"
    )

    require(
        flags.get("input_norm", "none") in [
            "none", "", None
        ],
        "Unexpected input normalization"
    )

    require(
        flags.get("best_ckpt_source") == "ema",
        "Expected EMA checkpoint"
    )

    cfg = json.loads(
        (REPO / "configs" / "lodo_q2.json")
        .read_text(encoding="utf-8")
    )

    expected_flags = cfg["arms"][row.arm]

    for key, expected in expected_flags.items():

        require(
            flags.get(key) == expected,
            f"{row.arm}: flag mismatch {key}: "
            f"{flags.get(key)} vs {expected}"
        )

    model = build_net(flags, device)

    state = load_weights(row)

    model.load_state_dict(state, strict=True)
    del state

    model = model.to(device)
    model.eval()

    return model, flags, config_path


def get_dataset(fold, split):

    return WeedsGaloreDataset(
        dataset_path=str(DATASET),
        dataset_size=None,
        in_bands=5,
        num_classes=3,
        is_training=False,
        split=split,
        augmentation=False,
        split_dir=str(
            E1_ROOT / "splits_lodo" / fold
        ),
        norm_stats=None,
    )


def predict_mask(model, image, device):

    x = torch.as_tensor(
        np.ascontiguousarray(image),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    require(
        tuple(x.shape) == (1, 5, 600, 600),
        f"Unexpected input shape: {tuple(x.shape)}"
    )

    require(
        torch.isfinite(x).all().item(),
        "Input contains NaN/Inf"
    )

    with torch.inference_mode():

        pred = core.predict(model, x, "none")

    if torch.is_tensor(pred):
        pred = pred.detach().cpu().numpy()

    pred = np.asarray(pred)

    if pred.shape == (1, 3, 600, 600):
        require(
            np.isfinite(pred).all(),
            "Non-finite logits"
        )
        pred = pred.argmax(axis=1)

    elif pred.shape == (3, 600, 600):
        require(
            np.isfinite(pred).all(),
            "Non-finite logits"
        )
        pred = pred.argmax(axis=0)

    pred = np.squeeze(pred)

    require(
        pred.shape == (600, 600),
        f"Unexpected prediction shape: {pred.shape}"
    )

    require(
        np.isin(pred, [0, 1, 2]).all(),
        f"Invalid prediction labels: {np.unique(pred)}"
    )

    return pred.astype(np.uint8)


def get_confusion(gt, pred, ignore_index):

    gt = np.asarray(gt).squeeze().astype(np.int64)

    require(
        gt.shape == (600, 600),
        f"Wrong GT shape: {gt.shape}"
    )

    valid = np.asarray(
        core.valid_mask(gt, ignore_index),
        dtype=bool,
    )

    require(
        np.isin(gt[valid], [0, 1, 2]).all(),
        f"Invalid GT classes: {np.unique(gt[valid])}"
    )

    cm = np.bincount(
        3 * gt[valid] + pred[valid].astype(np.int64),
        minlength=9,
    ).reshape(3, 3)

    return cm


def run_smoke():

    start = time.time()

    require(
        torch.cuda.is_available(),
        "CUDA unavailable"
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        flush=True,
    )

    require(
        sha(PROTOCOL) == EXPECTED_PROTOCOL_SHA,
        "E9.03 protocol SHA mismatch"
    )

    protocol = json.loads(
        PROTOCOL.read_text(encoding="utf-8")
    )

    require(
        sha(MANIFEST)
        == protocol["checkpoint_manifest_sha256"],
        "Manifest SHA mismatch"
    )

    manifest = pd.read_csv(
        MANIFEST,
        keep_default_na=False,
    )

    refs = pd.read_csv(REFERENCES)

    smoke_rows = manifest[
        (manifest["part"] == 1)
        & (
            manifest["arm"].isin(
                protocol["new_arms"]
            )
        )
    ].copy()

    require(
        len(smoke_rows) == 3,
        "Expected three smoke checkpoints"
    )

    cm_cols = [
        f"cm_{i}{j}"
        for i in range(3)
        for j in range(3)
    ]

    results = []

    for row in smoke_rows.itertuples(index=False):

        t0 = time.time()

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        print(
            f"\nSTART {row.arm} | "
            f"{row.fold} | seed {row.seed}",
            flush=True,
        )

        model, flags, config_path = get_model(
            row, device
        )

        params = sum(
            p.numel() for p in model.parameters()
        )

        print(
            f"PASS strict load | "
            f"LLR={flags.get('llr_source')} | "
            f"params={params:,}",
            flush=True,
        )

        ds = get_dataset(row.fold, "test")

        require(
            len(ds) == 48,
            f"Expected 48 images, got {len(ds)}"
        )

        ref_record = refs[
            (refs["arm"] == row.arm)
            & (refs["part"] == row.part)
        ]

        require(
            len(ref_record) == 1,
            "Missing or duplicate E1 reference"
        )

        ref_record = ref_record.iloc[0]

        reference_path = Path(
            ref_record["reference"]
        )

        require(
            sha(reference_path)
            == ref_record["sha256"],
            "E1 per-image reference SHA changed"
        )

        ref = pd.read_csv(
            reference_path
        ).set_index("name")

        predictions = {}
        issues = []

        total_cm = np.zeros(
            (3, 3),
            dtype=np.int64,
        )

        for idx in range(len(ds)):

            image, _, binary_label = ds[idx]

            name = str(ds.img_list[idx])

            pred = predict_mask(
                model, image, device
            )

            cm = get_confusion(
                binary_label,
                pred,
                flags.get("ignore_index", -1),
            )

            expected_cm = (
                ref.loc[name, cm_cols]
                .to_numpy(dtype=np.int64)
                .reshape(3, 3)
            )

            if not np.array_equal(cm, expected_cm):

                issues.append({
                    "arm": row.arm,
                    "name": name,
                    "computed": cm.tolist(),
                    "expected": expected_cm.tolist(),
                    "absolute_difference": int(
                        np.abs(cm - expected_cm).sum()
                    ),
                })

            predictions[name] = pred
            total_cm += cm

        torch.cuda.synchronize(device)

        if issues:

            issue_path = (
                OUT / f"{row.arm}_mismatches.json"
            )

            issue_path.write_text(
                json.dumps(issues, indent=2),
                encoding="utf-8",
            )

            print("First mismatch:", issues[0])

            raise RuntimeError(
                f"{row.arm}: {len(issues)} mismatches. "
                f"See {issue_path}"
            )

        require(
            set(predictions) == set(ref.index),
            "Mask image IDs mismatch"
        )

        mask_path = (
            OUT /
            f"E1_{row.arm}_part01_seed0_none_masks.npz"
        )

        temp_path = mask_path.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp_path,
            **predictions,
        )

        with np.load(
            temp_path,
            allow_pickle=False,
        ) as saved:

            require(
                set(saved.files) == set(predictions),
                "NPZ image coverage mismatch"
            )

            for name, pred in predictions.items():

                require(
                    np.array_equal(saved[name], pred),
                    f"Mask reload mismatch: {name}"
                )

        os.replace(temp_path, mask_path)

        tp = int(total_cm[2, 2])
        fp = int(total_cm[:, 2].sum() - tp)
        fn = int(total_cm[2, :].sum() - tp)

        weed_iou = 100 * tp / (tp + fp + fn)

        peak = (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        )

        record = {
            "arm": row.arm,
            "part": int(row.part),
            "fold": row.fold,
            "seed": int(row.seed),
            "tta": "none",
            "images": len(predictions),
            "matched_confusions": len(predictions),
            "params": params,
            "weed_iou_pct": weed_iou,
            "checkpoint_sha256": row.checkpoint_sha256,
            "config_sha256": sha(config_path),
            "reference_sha256": sha(reference_path),
            "masks": str(mask_path),
            "masks_sha256": sha(mask_path),
            "peak_allocated_mib": peak,
            "elapsed_seconds": time.time() - t0,
        }

        results.append(record)

        print(
            f"PASS {row.arm:16s} | "
            f"48/48 confusion matrices matched | "
            f"weed IoU={weed_iou:.3f}% | "
            f"{peak:.1f} MiB | "
            f"{time.time()-t0:.1f} s",
            flush=True,
        )

        del model, ds, predictions
        gc.collect()
        torch.cuda.empty_cache()

    result_df = pd.DataFrame(results)

    require(
        result_df["images"].sum() == 144,
        "Expected 144 verified masks"
    )

    result_df.to_csv(
        OUT / "E9_04_verified_masks.csv",
        index=False,
    )

    report = {
        "status": "PASS",
        "protocol_sha256": sha(PROTOCOL),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "results": results,
        "elapsed_seconds": time.time() - start,
    }

    report_path = OUT / "E9_04_PASS.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nSMOKE TEST SUMMARY")

    print(
        result_df[
            [
                "arm",
                "params",
                "images",
                "matched_confusions",
                "weed_iou_pct",
            ]
        ].round(3).to_string(index=False)
    )

    print("\nReport:", report_path)

    print(
        f"Elapsed: {(time.time()-start)/60:.2f} min"
    )

    print(
        "E9.04 SMOKE PASS | "
        "3 checkpoints | "
        "144 masks | "
        "144/144 E1 confusion matrices matched"
    )


if __name__ == "__main__":
    run_smoke()
