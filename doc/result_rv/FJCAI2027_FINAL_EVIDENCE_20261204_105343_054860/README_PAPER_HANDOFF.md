# FJCAI2027 — Final paper evidence

## Authoritative results

Use master_results/ for all final numerical tables.
The accepted master results contain 26 training runs,
52 test evaluations, 26 validation records,
112 segmentation bootstrap rows and 48 size bootstrap rows.

## Source priority

1. Verified Cell 32 master results.
2. Verified original paper evidence.
3. Verified DeepLabV3+, RGB-only and spectral archives.
4. Supplementary audit candidates, after checking run identity.

Do not substitute old exp30 or exp31 results for the
accepted master results.

## Manuscript requirements

- Report five-seed mean and sample standard deviation
  for the SegFormer ablation study.
- Report DeepLabV3+ as a descriptive seed0 comparison.
- U-Net is not included in the verified master table.
- RGB-only LLR masks NIR and Red-edge only in refinement.
- The encoder retains all five multispectral channels.
- Use observed deltas from the master bootstrap tables.
- Preserve the exploratory test qualification.
- Do not claim an independently verified external test.
- Distinguish instance macro pixel recall from detection recall.
- Do not claim raw LLR is best for all instance sizes.
- Use original qualitative figures, not screenshots.
- Do not claim four-step gradient accumulation.
- Distinguish parameter overhead from computational overhead.

## Checkpoints

Large checkpoint backups remain separate.
See CHECKPOINT_BACKUP_REFERENCES.json.

## Next step

Update the original FJCAI2027 Word manuscript directly.
No further Kaggle training or inference is required
for this manuscript evidence package.
