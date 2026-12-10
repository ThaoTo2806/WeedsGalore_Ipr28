# E3 baselines (LODO, Q2 plan) — lock, setup and preflight

Five baselines plus the shared `raw_msi` arm (reused from E1 when the config hash matches).
All entries are locked in `configs/lodo_q2.json` → `"baselines"` and are checked by
`src/nets/journal_baselines.py:_check_lock` at **every** build (train, eval, E7, E8, preflight).

| Arm | Model | Source / version | License | Weights (pretraining data) | 5-band first layer | 600×600 |
|---|---|---|---|---|---|---|
| `unet` | repo U-Net (`src/nets/unet.py`) | this repo @ `5c2e14cb` + source SHA-256 | Apache-2.0 | from scratch | native 5-band | native |
| `deeplabv3plus` | DeepLabV3+ ResNet50, OS 8 | repo (`src/nets/deeplabv3plus`, from VainF) | MIT | torchvision `resnet50-19c8e357.pth` (ImageNet-1k) | conv1 **replaced** by a randomly initialised `Conv2d(5,64,7,2,3)`; RGB kernel discarded (original WeedsGalore protocol) | native |
| `upernet` | UPerNet-ResNet50 | `segmentation-models-pytorch==0.5.0` | MIT | same ResNet50 file (= smp `resnet50/imagenet`) | smp `patch_first_conv`: band *i* ← RGB filter *i* mod 3, ×3/5 (asserted at build) | pad 608, crop 600 (smp raises on 600) |
| `mamba` | **VM-UNet** (Ruan & Xiang 2024) | JCruan519/VM-UNet @ `b87827eb`, ported to `src/nets/third_party/vmunet.py`; kernel `mamba-ssm==2.3.2.post1` | Apache-2.0 (+ MIT weights) | VMamba-S v0 ImageNet-1k (`#v0cls/vssmsmall_dp03_ckpt_epoch_238.pth`, SHA-256 `8a9b3d39…`) | `patch_embed` 3→5 with the smp rule | pad 608, crop 600 (odd PatchMerging otherwise) |
| `remote` | **FarSeg** (Zheng et al., CVPR 2020) | torchgeo v0.10.1 `farseg.py`, vendored in `src/nets/third_party/farseg.py` | MIT | same ResNet50 file (ImageNet-1k) | smp rule | pad 608, crop 600 (decoder levels 150 vs 152 otherwise) |

The pretrained backbones used ImageNet-1k weights. No WeedsGalore images were used for model
initialization in this experiment. ResNet50 SHA-256:
`19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097`.

## What the lock enforces
* no empty value and no placeholder (`<...>`, `TODO`, `PIN_VERSION`, `RECORD_AT_RUN_TIME`, …) anywhere in an entry;
* `requires`: installed distribution version == pinned (local `+cu…` labels ignored);
* `code_sha256`: own/vendored model files unchanged (CRLF→LF normalised). **Editing one of these
  files requires updating the hash** (`tests/test_lodo_protocol.py` checks it);
* pretrained entries: `weights_sha256` (64 hex) checked before `torch.load`, `pretrain_data` filled.

`run_config.json` of every new run records: `pretrained_backbone_files` (file actually read by the
ResNet loader + SHA-256), `first_layer_5band`, and `journal_baseline.lock` (config path, SHA-256 and
the full entry) + `journal_baseline.init` (loaded tensors, conv1 rule).

## Kaggle setup (torch 2.11.0+cu130, Python 3.13, T4 sm_75)
```bash
pip install segmentation-models-pytorch==0.5.0
# mamba-ssm has no wheel for torch 2.11: build selective_scan_cuda ONCE (long; needs nvcc 13.x),
# keep the wheel as a Kaggle Dataset and pip-install it in later sessions.
nvcc --version
MAMBA_FORCE_BUILD=TRUE MAMBA_KEEP_CUDA_BUILD=TRUE pip wheel mamba-ssm==2.3.2.post1 \
    --no-build-isolation --no-deps -w /kaggle/working/wheels
pip install --no-deps /kaggle/working/wheels/mamba_ssm-2.3.2.post1*.whl
mkdir -p ckpts
wget -O ckpts/resnet50-19c8e357.pth https://download.pytorch.org/models/resnet50-19c8e357.pth
wget -O ckpts/vssmsmall_dp03_ckpt_epoch_238.pth \
    "https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmsmall_dp03_ckpt_epoch_238.pth"
```
Only the compiled `selective_scan_cuda` module is used (wrapper vendored), so the rest of
`mamba_ssm` (Mamba2/Mamba3/Triton) is never imported.

## Preflight (mandatory)
Runs one synthetic FP16 optimization step per baseline at batch size 8, then checks strict checkpoint reload.
```bash
python src/scripts/e3_baseline_preflight.py --config configs/lodo_q2.json \
    --ckpt_resnet ckpts/resnet50-19c8e357.pth --baseline_weights ckpts/vssmsmall_dp03_ckpt_epoch_238.pth \
    --batch_size 8 --out /kaggle/working/e3_preflight.json
```
Checks lock + versions, file hashes, CUDA-vs-reference selective scan (fwd + grads), 600×600 eval
forward → `[1,3,600,600]`, one FP16 forward/backward + Adam update on random data at the protocol
micro-batch (peak memory incl. backward), and the evaluator rebuild (`pretrained=False` + `load_state_dict(strict=True)`). Keep the JSON with the batch.
If VM-UNet runs out of memory at batch 8, stop and decide (do not silently change the protocol).

## Training / evaluation
Batch 01 = fold `lodo_2023-05-25`, seed 0, all 5 baselines. `raw_msi` is not retrained: it comes from
the 20 audited E1 test results. First a dry-run (prints commands only); it must list exactly
**5 train commands** (`# E3: 5 to run`):
```bash
python src/scripts/run_lodo.py --config configs/lodo_q2.json --exp E3 --base_run_config <B2_RAW run_config> \
    --dataset_path <root> --ckpt_resnet ckpts/resnet50-19c8e357.pth \
    --baseline_weights ckpts/vssmsmall_dp03_ckpt_epoch_238.pth \
    --arms deeplabv3plus,unet,upernet,mamba,remote --folds lodo_2023-05-25 --seeds 0
```
Only after checking the 5 commands, re-run the identical command with `--execute` appended.
Never omit `--arms/--folds/--seeds`: without them the full E3 grid (6 arms x 4 folds x 5 seeds) is selected.
`run_lodo.py` passes `--ckpt_resnet_sha256` from `"ckpt_resnet.sha256"` to DeepLabV3+/UPerNet/FarSeg
and `--baseline_weights` to VM-UNet. Package each batch as before (`config/lodo_q2.json` next to the
runs). `eval_lodo.py` (and E7/E8) rebuild a baseline from that packaged config — searched upwards
from the run dir, or `--baseline_lock <batch>/config/lodo_q2.json` — and refuse it if its
`baselines[kind]` differs from the entry stored in `run_config.json`.
