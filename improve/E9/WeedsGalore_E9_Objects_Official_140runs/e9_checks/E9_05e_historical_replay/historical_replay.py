
from pathlib import Path
import json
import time
import gc
import inspect
import hashlib

import numpy as np
import pandas as pd
import torch

import e9_historical_module as replay
import eval_lodo
import datasets

W = Path("/kaggle/working")

OLD = (
    W / "e9_checks/E9_05d_historical_source"
    / "E1_original"
)

OUT = W / "E9_evaluation/test_predictions"
FIX = W / "e9_checks/E9_05e_historical_replay"

E1 = (
    W / "WeedsGalore_Ipr28/improve"
    / "WeedsGalore_E1_LODO_Official_140runs"
)

MANIFEST = (
    W / "e9_checks/E9_02_checkpoints"
    / "E9_02_verified_checkpoints.csv"
)

audit = json.loads(
    (OUT / "E9_05b_replay_audit.json").read_text()
)

manifest = pd.read_csv(MANIFEST).fillna("")

device = torch.device("cuda:0")

print("\n[3] MODULE ORIGIN")

for mod in [eval_lodo, replay.core, datasets]:

    path = Path(inspect.getfile(mod)).resolve()

    print(mod.__name__, "|", path)

    if not path.is_relative_to(OLD.resolve()):
        raise RuntimeError(
            f"Historical import failed: {path}"
        )

print("GPU:", torch.cuda.get_device_name(0))

pairs = sorted({
    (x["arm"], int(x["part"]))
    for x in audit["issues"]
})

assert len(pairs) == 4

CM = [
    f"cm_{i}{j}"
    for i in range(3)
    for j in range(3)
]

records = []
issues = []
total_images = 0
total_match = 0
total_pixel_diff = 0

for arm, part in pairs:

    t = time.time()

    selected = manifest[
        (manifest.arm == arm)
        & (manifest.part.astype(int) == part)
    ]

    assert len(selected) == 1

    row = next(selected.itertuples(index=False))

    key = (
        f"{arm}_part{part:02d}"
        f"_seed{int(row.seed)}"
    )

    print("\nSTART", key, flush=True)

    model, flags, cfg = replay.get_model(
        row, device
    )

    ds = replay.get_dataset(
        row.fold, "test"
    )

    csv = (
        E1 / "test_metrics"
        / arm / row.fold
        / f"seed{int(row.seed)}_none_per_image.csv"
    )

    ref = pd.read_csv(csv)

    assert not ref["name"].duplicated().any()

    ref = ref.set_index("name")

    previous_file = (
        OUT / "pending_masks"
        / f"{key}_pending.npz"
    )

    assert previous_file.is_file()

    masks = {}
    matched = 0
    pixel_diff = 0

    with np.load(
        previous_file,
        allow_pickle=False
    ) as previous:

        assert len(ref) == len(ds)

        assert set(previous.files) == set(ref.index)

        for i in range(len(ds)):

            image, _, gt = ds[i]

            name = str(ds.img_list[i])

            assert name in ref.index

            pred = replay.predict_mask(
                model, image, device
            )

            gt = np.asarray(gt).astype(np.int64)

            valid = replay.core.valid_mask(gt, -1)

            cm = replay.core.confusion(
                pred, gt, valid
            )

            cm = np.asarray(cm, dtype=np.int64)

            expected = (
                ref.loc[name, CM]
                .to_numpy(dtype=np.int64)
                .reshape(3, 3)
            )

            difference = int(
                np.abs(cm - expected).sum()
            )

            changed = int(
                np.count_nonzero(
                    pred != previous[name]
                )
            )

            pixel_diff += changed

            masks[name] = pred.astype(np.uint8)

            if difference == 0:
                matched += 1
            else:

                issues.append({
                    "arm": arm,
                    "part": part,
                    "seed": int(row.seed),
                    "name": name,
                    "computed": cm.tolist(),
                    "expected": expected.tolist(),
                    "absolute_difference": difference,
                    "minimum_changed_pixels":
                        difference // 2,
                    "different_vs_previous": changed
                })

                print(
                    " MISMATCH", name,
                    "| L1 =", difference,
                    "| replay pixel diff =", changed
                )

    assert len(masks) == len(ref)

    dest = FIX / f"{key}_historical.npz"

    np.savez_compressed(dest, **masks)

    with dest.open("rb") as f:
        digest = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    records.append({
        "arm": arm,
        "part": part,
        "seed": int(row.seed),
        "fold": row.fold,
        "images": len(ref),
        "matched": matched,
        "different_pixels_vs_E9_05b": pixel_diff,
        "mask_path": str(dest),
        "sha256": digest
    })

    total_images += len(ref)
    total_match += matched
    total_pixel_diff += pixel_diff

    print(
        f"{arm} | part {part:02d}"
        f" | {matched}/{len(ref)} E1 matched"
        f" | pixel diff vs E9.05b={pixel_diff}"
        f" | {time.time()-t:.1f}s",
        flush=True
    )

    del model, ds, masks
    gc.collect()
    torch.cuda.empty_cache()

assert total_images == 120

report = {
    "historical_commit":
        "07d03c4d56c6cf35bb0419ca3031d74c3241e8f1",
    "checkpoints": len(records),
    "images": total_images,
    "matched_confusions": total_match,
    "remaining_mismatches": len(issues),
    "different_pixels_vs_E9_05b":
        total_pixel_diff,
    "records": records,
    "issues": issues
}

path = FIX / "E9_05e_historical_report.json"

path.write_text(
    json.dumps(report, indent=2)
)

pd.DataFrame(records).to_csv(
    FIX / "E9_05e_historical_manifest.csv",
    index=False
)

print("\n" + "=" * 72)
print("HISTORICAL REPLAY SUMMARY")
print("=" * 72)

print("Checkpoint:", len(records))
print("Images:", total_images)
print("Matched E1:", total_match)
print("Remaining mismatch:", len(issues))
print("Different pixels vs E9.05b:", total_pixel_diff)

print("\nReport:", path)

if total_match == total_images:

    print(
        "E9.05e HISTORICAL STRICT PASS"
        " | 120/120 matched"
    )

elif total_pixel_diff == 0:

    print(
        "E9.05e REPLAY STABLE"
        " | E1 discrepancies retained for audit"
    )

else:

    print(
        "E9.05e REVIEW REQUIRED"
        " | prediction differences detected"
    )
