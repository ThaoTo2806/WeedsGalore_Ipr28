# 36C.4 — RECONCILE COLOR GT, IMAP AND MASK
# ============================================================

section("36C.4 — GROUND TRUTH RECONCILIATION")

# These are OBSERVED color identities.
# They are not yet an approved semantic mapping.

OBSERVED_COLORS = {
    0: (0, 0, 0),
    2: (255, 0, 0),
    10000: (0, 255, 0),
}

scene_reports = []
frame_reports = []

global_joint = Counter()

for scene, expected_n in EXPECTED.items():

    root = DATA / scene

    frames = sorted(
        p.stem
        for p in (root / "tile" / "R").glob(
            "frame*.png"
        )
    )

    assert len(frames) == expected_n

    joint = Counter()
    empty_mask0 = 0
    empty_mask255 = 0
    all_black_gt = 0
    all_zero_rgb = 0
    mismatch_pixels = 0
    total_pixels = 0

    for frame in frames:

        gt = read_png(
            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_iMap.png"
        )

        color = read_png(
            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_color.png"
        )

        mask = read_png(
            root / "mask" / f"{frame}.png"
        )

        rgb = np.stack([
            read_png(
                root / "tile" / band
                / f"{frame}.png"
            )
            for band in ("R", "G", "B")
        ], axis=-1)

        assert gt.shape == (360, 480)
        assert color.shape == (360, 480, 3)
        assert mask.shape == gt.shape

        assert np.isin(
            gt, [0, 2, 10000]
        ).all()

        assert np.isin(
            mask, [0, 255]
        ).all()

        reconstructed = np.zeros_like(color)

        for code, rgb_code in OBSERVED_COLORS.items():

            reconstructed[gt == code] = rgb_code

        mismatch = int(np.sum(
            np.any(
                reconstructed != color,
                axis=-1
            )
        ))

        mismatch_pixels += mismatch
        total_pixels += gt.size

        # Inspect whether mask correlates with
        # image padding / missing spectral data.

        all_bands_zero = np.ones(
            gt.shape, dtype=bool
        )

        for band in BANDS:

            arr = read_png(
                root / "tile" / band
                / f"{frame}.png"
            )

            all_bands_zero &= (arr == 0)

        rec = {
            "scene": scene,
            "frame": frame,
            "color_imap_mismatch_pixels": mismatch,
            "mask0_pixels": int(np.sum(mask == 0)),
            "mask255_pixels": int(np.sum(mask == 255)),
            "black_gt_pixels": int(np.sum(gt == 0)),
            "red_gt_pixels": int(np.sum(gt == 2)),
            "green_gt_pixels": int(np.sum(gt == 10000)),
            "all_bands_zero_pixels": int(
                all_bands_zero.sum()
            ),
        }

        if not np.any(mask == 0):
            empty_mask0 += 1

        if not np.any(mask == 255):
            empty_mask255 += 1

        if np.all(gt == 0):
            all_black_gt += 1

        if not np.any(rgb):
            all_zero_rgb += 1

        for mask_code in (0, 255):

            region = mask == mask_code

            for gt_code in (0, 2, 10000):

                count = int(np.sum(
                    region & (gt == gt_code)
                ))

                key = (
                    f"mask={mask_code},"
                    f"gt={gt_code}"
                )

                joint[key] += count
                rec[key] = count

            joint[
                f"mask={mask_code},all_bands_zero"
            ] += int(np.sum(
                region & all_bands_zero
            ))

            joint[
                f"mask={mask_code},any_band_nonzero"
            ] += int(np.sum(
                region & ~all_bands_zero
            ))

        frame_reports.append(rec)

    global_joint.update(joint)

    report = {
        "scene": scene,
        "frames": len(frames),
        "total_pixels": total_pixels,
        "color_imap_mismatch_pixels": mismatch_pixels,
        "frames_without_mask0": empty_mask0,
        "frames_without_mask255": empty_mask255,
        "all_black_gt_frames": all_black_gt,
        "all_zero_rgb_frames": all_zero_rgb,
        "joint_counts": dict(joint),
    }

    scene_reports.append(report)

    print("\nSCENE:", scene)
    print(json.dumps(report, indent=2))

assert len(frame_reports) == 970

print("\nGLOBAL JOINT COUNTS:")

print(json.dumps(
    dict(global_joint), indent=2
))

save_json(
    OUT / "scene_reconciliation.json",
    scene_reports
)

save_json(
    OUT / "frame_reconciliation.json",
    frame_reports
)

# ============================================================
# 36C.5 — COMPARE MASK POLARITIES
# ============================================================

section("36C.5 — MASK POLARITY EVIDENCE")

mask_evidence = {}

for mask_code in (0, 255):

    zero = global_joint[
        f"mask={mask_code},all_bands_zero"
    ]

    nonzero = global_joint[
        f"mask={mask_code},any_band_nonzero"
    ]

    total = zero + nonzero

    mask_evidence[str(mask_code)] = {
        "pixels": total,
        "all_bands_zero": zero,
        "any_band_nonzero": nonzero,
        "all_bands_zero_percent": (
            100.0 * zero / total
            if total else None
        ),
        "gt_black": global_joint[
            f"mask={mask_code},gt=0"
        ],
        "gt_red": global_joint[
            f"mask={mask_code},gt=2"
        ],
        "gt_green": global_joint[
            f"mask={mask_code},gt=10000"
        ],
    }

print(json.dumps(
    mask_evidence, indent=2
))

save_json(
    OUT / "mask_polarity_evidence.json",
    mask_evidence
)

# ============================================================
# 36C.6 — VISUAL AUDIT
#
# Selection uses GT and mask only.
# No predictions or model performance.
# ============================================================

section("36C.6 — VISUAL GROUND TRUTH AUDIT")

visual_selection = []

for scene in EXPECTED:

    records = [
        r for r in frame_reports
        if r["scene"] == scene
    ]

    # Select a frame with visible red and green
    # annotations, and a frame with both mask values.

    annotated = max(
        records,
        key=lambda r: min(
            r["red_gt_pixels"],
            r["green_gt_pixels"]
        )
    )

    mixed_mask = max(
        records,
        key=lambda r: min(
            r["mask0_pixels"],
            r["mask255_pixels"]
        )
    )

    selected = [
        ("Annotated example", annotated),
        ("Mixed-mask example", mixed_mask),
    ]

    fig, axes = plt.subplots(
        2, 6,
        figsize=(21, 7)
    )

    for row, (reason, rec) in enumerate(selected):

        frame = rec["frame"]
        root = DATA / scene

        rgb = np.stack([
            read_png(
                root / "tile" / b
                / f"{frame}.png"
            )
            for b in ("R", "G", "B")
        ], axis=-1)

        color = read_png(
            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_color.png"
        )

        gt = read_png(
            root / "groundtruth"
            / f"{scene}_{frame}_GroundTruth_iMap.png"
        )

        mask = read_png(
            root / "mask" / f"{frame}.png"
        )

        rgb_display = rgb.astype(
            np.float32
        ) / 255.0

        # Visualization only.
        # Never used as model preprocessing.

        overlay = rgb_display.copy()

        foreground = np.any(
            color != 0, axis=-1
        )

        overlay[foreground] = (
            0.5 * rgb_display[foreground]
            + 0.5 * color[foreground] / 255.0
        )

        mask0_view = rgb.copy()
        mask0_view[mask != 0] = 0

        mask255_view = rgb.copy()
        mask255_view[mask != 255] = 0

        panels = [
            (rgb, "RGB"),
            (color, "Official color GT"),
            (overlay, "RGB + GT overlay"),
            (mask, "Mask: white=255"),
            (mask0_view, "Keep mask=0"),
            (mask255_view, "Keep mask=255"),
        ]

        for col, (image, title) in enumerate(panels):

            ax = axes[row, col]

            if image.ndim == 2:

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255
                )

            else:
                ax.imshow(image)

            ax.set_title(title, fontsize=11)
            ax.axis("off")

        axes[row, 0].set_title(
            f"{frame}\n{reason}\nRGB",
            fontsize=10
        )

        visual_selection.append({
            "scene": scene,
            "frame": frame,
            "reason": reason,
        })

        print(
            scene, frame,
            "| red:", rec["red_gt_pixels"],
            "| green:", rec["green_gt_pixels"],
            "| mask0:", rec["mask0_pixels"],
            "| mask255:", rec["mask255_pixels"]
        )

    fig.suptitle(
        f"WeedMap RedEdge — Scene {scene}",
        fontsize=16
    )

    plt.tight_layout()

    fig.savefig(
        OUT / f"scene_{scene}_visual_audit.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

save_json(
    OUT / "visual_selection.json",
    visual_selection
)

# ============================================================
# 36C.7 — SOURCE PREPROCESSING AUDIT
# ============================================================

section("36C.7 — SOURCE PREPROCESSING AUDIT")

source_candidates = []

src = REPO / "src"

pattern = re.compile(
    r"imread|Image\.open|255\.0|65535|"
    r"normalize|normalization|"
    r"input_scale|resize|interpolate|"
    r"llr_source|raw_rgb|"
    r"strict=True|rot90|"
    r"weed_bias|spectral_indices",
    re.I
)

for path in sorted(src.rglob("*.py")):

    rel = path.relative_to(REPO).as_posix()

    relevant = (
        "weedmap_evaluation" in rel
        or "llr_extension_eval" in rel
        or rel.endswith("segformer.py")
        or "datasets/weedsgalore" in rel
        or rel.endswith("dataset.py")
    )

    if not relevant:
        continue

    body = path.read_text(
        errors="replace"
    )

    lines = body.splitlines()

    hits = [
        i for i, line in enumerate(lines)
        if pattern.search(line)
    ]

    if not hits:
        continue

    source_candidates.append({
        "path": rel,
        "sha256": sha256_file(path),
    })

    print("\nSOURCE:", rel)

    selected = set()

    for i in hits[:60]:

        selected.update(
            range(
                max(0, i-2),
                min(len(lines), i+3)
            )
        )

    for i in sorted(selected):

        print(
            f"L{i+1}: {lines[i][:350]}"
        )

    copy_name = rel.replace("/", "__")

    (OUT / copy_name).write_text(body)

save_json(
    OUT / "source_preprocessing_inventory.json",
    source_candidates
)

# ============================================================
# 36C.8 — PROPOSE PROTOCOL
#
# Keep unresolved semantic decisions explicit.
# Do NOT create a frozen protocol yet.
# ============================================================

section("36C.8 — PROPOSED EVALUATION PROTOCOL")

protocol = {
    "protocol_version": "weedmap_zero_shot_v1_draft",
    "status": "REVIEW_REQUIRED_NOT_FROZEN",

    "source_dataset": "WeedsGalore",
    "target_dataset": "WeedMap RedEdge",

    "evaluation_type": (
        "exploratory_zero_shot_cross_dataset"
    ),

    "previous_target_dataset_exposure": True,
    "untouched_independent_test": False,

    "scenes": list(EXPECTED),
    "candidate_frames": 970,

    "checkpoints": 25,
    "checkpoint_type": "final_ema",
    "checkpoint_sha_verified": True,

    "training": False,
    "fine_tuning": False,
    "target_based_model_selection": False,
    "target_based_threshold_tuning": False,
    "target_based_normalization": False,

    "band_order": BANDS,
    "input_dtype": "float32",

    # Proposed to match source uint8 PNG scaling.
    "input_scaling_proposed": "uint8_divide_255",

    # Proposed native resolution:
    # no artificial upsampling to 600x600.
    "input_size_proposed": [360, 480],

    "prediction_size": [360, 480],

    "spectral_coregistration_verified": False,
    "radiometric_equivalence_verified": False,

    "observed_imap_color_mapping": {
        "0": [0, 0, 0],
        "2": [255, 0, 0],
        "10000": [0, 255, 0],
    },

    # Deliberately unresolved.
    "semantic_label_source": None,
    "semantic_class_mapping": None,
    "valid_mask_value": None,
    "ignore_policy": None,

    "empty_valid_frame_policy_proposed": (
        "retain_in_inventory_but_exclude_from_metrics"
    ),

    "tta_modes": ["none", "d4"],
    "d4_aggregation": "mean_inverse_aligned_logits",
    "prediction_rule": "argmax",
    "weed_bias": 0.0,

    "primary_metrics": [
        "mIoU",
        "IoU_weed",
    ],

    "secondary_metrics": [
        "IoU_bg",
        "IoU_crop",
        "Precision_weed",
        "Recall_weed",
    ],

    "aggregation": (
        "pooled_confusion_per_seed_then_mean_sd"
    ),

    "per_scene_metrics": True,
    "undefined_metric_policy": (
        "NaN_if_denominator_zero_report_support"
    ),

    "no_scene_selection_by_predictions": True,

    "planned_checkpoint_tta_combinations": 50,

    "protocol_frozen": False,
    "inference_authorized": False,
}

save_json(
    OUT / "weedmap_protocol_DRAFT.json",
    protocol
)

print(json.dumps(protocol, indent=2))

# ============================================================
# 36C.9 — FINAL REPORT
# ============================================================

section("36C.9 — FINAL REPORT")

total_mismatch = sum(
    r["color_imap_mismatch_pixels"]
    for r in scene_reports
)

report = {
    "cell": "36C",

    "checkpoint_sha_verified": len(checkpoints),
    "canonical_files_sha_verified": verified_files,

    "scenes_audited": len(scene_reports),
    "frames_audited": len(frame_reports),

    "color_imap_mismatch_pixels": total_mismatch,

    "observed_color_mapping_consistent": (
        total_mismatch == 0
    ),

    "documentation_retrieved": sum(
        r["retrieved"]
        for r in documentation
    ),

    "documentation_sources": documentation,

    "mask_evidence": mask_evidence,

    "visual_audit_images": 5,
    "visual_examples": len(visual_selection),

    "official_semantic_mapping_verified": False,
    "official_mask_polarity_verified": False,

    "protocol_draft_created": True,
    "protocol_frozen": False,

    "previous_dataset_exposure": True,
    "training_started": False,
    "inference_started": False,

    "elapsed_seconds": round(
        time.time() - START, 2
    ),

    "status": (
        "RECONCILIATION_COMPLETE_REVIEW_REQUIRED"
    ),
}

save_json(
    OUT / "cell36c_report.json",
    report
)

print(json.dumps(report, indent=2))

print("\nAUDIT DIRECTORY:", OUT)

print("CHECKPOINTS VERIFIED: 25/25")
print("CANONICAL FILES VERIFIED: 7760/7760")
print("FRAMES AUDITED: 970/970")

print("PROTOCOL FROZEN: NO")
print("TRAINING STARTED: NO")
print("INFERENCE STARTED: NO")

print("STOP — REVIEW LABEL AND MASK EVIDENCE")