"""Frozen evaluator for the LLR extension study (DeepLabV3+ multi-seed, RGB-only refinement).

Protocol (matches the Cell 17 evaluation): FP32, batch 1, scale 1.0, no augmentation, strict
checkpoint load, TTA = none | d4 where d4 averages the MEAN LOGITS of the 8 dihedral views after
the inverse transform (NOT softmax probabilities, unlike exp12_utils.predict_probs), argmax,
pooled confusion matrix, 3-px boundary F1, size-bin instance recall, per-image outputs.

  python src/scripts/llr_extension_eval.py eval --arch segformer --llr_source raw_rgb \
      --ckpt <run>/final_ema.pth --dataset_path <root> --split test --tta none,d4 --out_prefix <dir>/seed0
  python src/scripts/llr_extension_eval.py bootstrap --a "<dirA>/seed*_d4_cm.npy" \
      --b "<dirB>/seed*_d4_cm.npy" --out <file>.json

The test split was previously exposed: report results as exploratory.
"""
import argparse, csv, glob, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt

from ccmc_metrics import load_instance_map, weed_instances

NUM_CLASSES = 3
BF1_TOL = 3
SIZE_EDGES = (45, 147)  # small <= 45 px, medium 46-147 px, large > 147 px
BIN_NAMES = ('small', 'medium', 'large')
D4 = [(k, f) for f in (False, True) for k in range(4)]


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def build_model(a, device):
  if a.arch == 'segformer':
    from nets import SegFormer5Band
    net = SegFormer5Band(num_classes=NUM_CLASSES, pretrained_backbone=True, in_channels=5,
                         use_low_level_refine=a.llr_source != 'baseline',
                         use_multiscale_fusion=True,
                         llr_source='none' if a.llr_source == 'baseline' else a.llr_source,
                         backbone=a.backbone)
  else:
    from nets import deeplabv3plus_resnet50
    net = deeplabv3plus_resnet50(num_classes=NUM_CLASSES, pretrained_backbone=False)
    net.backbone.conv1 = nn.Conv2d(5, net.backbone.conv1.out_channels, kernel_size=7, stride=2,
                                   padding=3, bias=False)
  state = torch.load(a.ckpt, map_location='cpu', weights_only=False)
  if isinstance(state, dict) and 'model' in state and 'optimizer' in state:
    state = state['model']
  state = {k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}
  net.load_state_dict(state, strict=True)
  return net.to(device).eval()


def _transform(x, k, flip):
  x = torch.rot90(x, k, dims=(2, 3))
  return torch.flip(x, dims=(3,)) if flip else x


def _inverse(x, k, flip):
  x = torch.flip(x, dims=(3,)) if flip else x
  return torch.rot90(x, -k, dims=(2, 3))


@torch.no_grad()
def predict(net, x, tta):
  views = [(0, False)] if tta == 'none' else D4
  total = None
  for k, f in views:
    out = _inverse(net(_transform(x, k, f)).float(), k, f)
    total = out if total is None else total + out
  return (total / len(views)).argmax(1)[0].cpu().numpy().astype(np.uint8)


def confusion(pred, label):
  return np.bincount(label.ravel().astype(np.int64) * NUM_CLASSES + pred.ravel(),
                     minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def inner_boundary(mask):
  m = mask.astype(np.uint8)
  return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def boundary_counts(pred_mask, gt_mask):
  """(matched_pred, n_pred, matched_gt, n_gt) for one class, tolerance BF1_TOL px (Euclidean)."""
  bp, bg = inner_boundary(pred_mask), inner_boundary(gt_mask)
  n_p, n_g = int(bp.sum()), int(bg.sum())
  m_p = int((distance_transform_edt(~bg)[bp] <= BF1_TOL).sum()) if n_p and n_g else 0
  m_g = int((distance_transform_edt(~bp)[bg] <= BF1_TOL).sum()) if n_p and n_g else 0
  return m_p, n_p, m_g, n_g


def size_bin(area):
  return 0 if area <= SIZE_EDGES[0] else 1 if area <= SIZE_EDGES[1] else 2


def miou_from_cm(cm):
  inter = np.diag(cm).astype(float)
  union = cm.sum(0) + cm.sum(1) - np.diag(cm)
  iou = inter / np.maximum(union, 1)
  return iou, float(iou.mean())


def run_eval(a):
  from datasets import WeedsGaloreDataset
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  net = build_model(a, device)
  ds = WeedsGaloreDataset(dataset_path=a.dataset_path, dataset_size=None, in_bands=5,
                          num_classes=NUM_CLASSES, is_training=False, split=a.split,
                          augmentation=False)
  names = [str(n) for n in ds.img_list]
  for tta in a.tta.split(','):
    cms, rows = [], []
    bf = np.zeros((2, 4), np.int64)
    recall = [[] for _ in BIN_NAMES]
    for i, name in enumerate(names):
      img, _, label = ds[i]
      x = torch.as_tensor(np.asarray(img), dtype=torch.float32)[None].to(device)
      label = np.asarray(label).astype(np.int64)
      pred = predict(net, x, tta)
      assert pred.shape == label.shape, (pred.shape, label.shape)
      cm = confusion(pred, label)
      cms.append(cm)
      row = {'image': name, 'miou': miou_from_cm(cm)[1]}
      for c in (1, 2):
        counts = boundary_counts(pred == c, label == c)
        bf[c - 1] += counts
      inst, _ = weed_instances(label, load_instance_map(a.dataset_path, name))
      for iid in np.unique(inst[inst > 0]):
        region = inst == iid
        recall[size_bin(int(region.sum()))].append(float((pred[region] == 2).mean()))
      rows.append(row)
    cms = np.stack(cms)
    iou, miou = miou_from_cm(cms.sum(0))

    def f1(c):
      mp, npd, mg, ng = bf[c]
      p, r = mp / max(npd, 1), mg / max(ng, 1)
      return 2 * p * r / max(p + r, 1e-12)
    bf1 = {'crop': f1(0), 'weed': f1(1)}
    bf1['foreground'] = (bf1['crop'] + bf1['weed']) / 2
    summary = {
        'arch': a.arch, 'llr_source': a.llr_source, 'backbone': a.backbone, 'split': a.split,
        'tta': tta, 'logit_averaging': tta == 'd4', 'precision': 'fp32', 'n_images': len(names),
        'miou': miou, 'iou': dict(zip(('background', 'crop', 'weed'), iou.tolist())),
        'bf1_3px': bf1,
        'size_recall': {b: {'n': len(r), 'macro_recall': float(np.mean(r)) if r else None}
                        for b, r in zip(BIN_NAMES, recall)},
        'ckpt': a.ckpt, 'ckpt_sha256': sha256(a.ckpt),
        'status': 'exploratory_previously_exposed' if a.split == 'test' else 'dev',
    }
    prefix = f'{a.out_prefix}_{tta}'
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    np.save(f'{prefix}_cm.npy', cms)
    with open(f'{prefix}_per_image.csv', 'w', newline='') as fh:
      w = csv.DictWriter(fh, fieldnames=['image', 'miou'])
      w.writeheader()
      w.writerows(rows)
    Path(f'{prefix}_summary.json').write_text(json.dumps(summary, indent=2))
    print(tta, f'mIoU={miou * 100:.2f}', iou.round(4).tolist(), 'BF1', bf1, flush=True)


def run_bootstrap(a):
  def load(pattern):
    files = sorted(glob.glob(pattern))
    assert files, f'no files match {pattern}'
    return files, np.stack([np.load(f) for f in files])  # (S, N, 3, 3)
  fa, ca = load(a.a)
  fb, cb = load(a.b)
  assert ca.shape[1:] == cb.shape[1:], 'arms must be evaluated on the same images'
  n = ca.shape[1]
  if a.indices:
    idx = np.load(a.indices)
    idx = idx[idx.files[0]] if hasattr(idx, 'files') else idx
  else:
    idx = np.random.RandomState(a.seed).randint(0, n, size=(a.n_boot, n))

  def seed_mean_miou(c, ids):
    pooled = c[:, ids].sum(1)  # (S, 3, 3)
    return np.mean([miou_from_cm(p)[1] for p in pooled])
  diffs = np.array([seed_mean_miou(ca, ids) - seed_mean_miou(cb, ids) for ids in idx])
  point = seed_mean_miou(ca, np.arange(n)) - seed_mean_miou(cb, np.arange(n))
  out = {'a_files': fa, 'b_files': fb, 'n_boot': int(len(idx)), 'seed': a.seed,
         'indices': a.indices or 'generated', 'delta_miou_pp': point * 100,
         'ci95_pp': [float(np.percentile(diffs, 2.5) * 100), float(np.percentile(diffs, 97.5) * 100)],
         'resampling': 'paired image resampling shared across seeds; test split exploratory'}
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  Path(a.out).write_text(json.dumps(out, indent=2))
  print(out)


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  e = sub.add_parser('eval')
  e.add_argument('--arch', choices=['segformer', 'deeplabv3plus'], default='segformer')
  e.add_argument('--llr_source', default='raw',
                 choices=['raw', 'none', 'f1', 'encoder_h2', 'raw_rgb', 'baseline'])
  e.add_argument('--backbone', default='b2')
  e.add_argument('--ckpt', required=True)
  e.add_argument('--dataset_path', required=True)
  e.add_argument('--split', default='test')
  e.add_argument('--tta', default='none,d4')
  e.add_argument('--out_prefix', required=True)
  b = sub.add_parser('bootstrap')
  b.add_argument('--a', required=True)
  b.add_argument('--b', required=True)
  b.add_argument('--out', required=True)
  b.add_argument('--n_boot', type=int, default=10000)
  b.add_argument('--seed', type=int, default=2027)
  b.add_argument('--indices', default='')
  a = ap.parse_args()
  run_eval(a) if a.cmd == 'eval' else run_bootstrap(a)


if __name__ == '__main__':
  sys.exit('DEPRECATED (round-1 draft, not Cell 17-19B compatible). Use llr_extension_eval_new.py; delete this file.')
