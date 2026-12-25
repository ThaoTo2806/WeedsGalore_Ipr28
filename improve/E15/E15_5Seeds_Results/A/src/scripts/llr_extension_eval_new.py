"""Frozen evaluator for the LLR extension study (DeepLabV3+ multi-seed, RGB-only refinement).

Protocol (README_LLR_CELL01_34, Cell 17-19B): FP32, batch 1, scale 1.0, no augmentation, strict
checkpoint load of final_ema.pth, TTA none | d4 (8 views, MEAN LOGITS; view = flip -> rot90(k),
inverse = rot90(-k) -> flip), argmax, pooled confusion matrix (ignore label excluded), 3-px
boundary F1 (inner 3x3 boundary, boundary points near ignore pixels excluded, Euclidean matching,
pooled counts), size-bin instance recall from OFFICIAL instance annotations only (no connected
components fallback), per-image / per-instance outputs with provenance.

  eval      one run (arm, seed) -> <out_dir>/<arm>/seed<S>_<tta>_{per_image,instances}.csv + summary.json
  bootstrap paired seed+image bootstrap and date-cluster sensitivity between two arms

The old Cell 13-17 evaluator is not in the repo. Reproduce its numbers on the existing Raw / baseline
checkpoints (e.g. Raw LLR 86.07 No-TTA / 86.39 D4 mean test mIoU) with --expect_miou before trusting
new results. The test split was previously exposed: results are exploratory.
Existing evidence (results/llr_revision) is never written to.
"""
import argparse, glob, hashlib, json, subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import numpy as np
import pandas as pd

from ccmc_metrics import load_instance_map

NUM_CLASSES = 3
BF1_TOL = 3
SIZE_EDGES = (45, 147)  # small <= 45 px, medium 46-147 px, large > 147 px
BIN_NAMES = ('small', 'medium', 'large')
D4 = [(k, f) for f in (False, True) for k in range(4)]
CM_COLS = [f'cm_{g}{p}' for g in range(NUM_CLASSES) for p in range(NUM_CLASSES)]
BF_COLS = [f'bf_{c}_{k}' for c in ('crop', 'weed') for k in ('mp', 'np', 'mg', 'ng')]
STAT_COLS = CM_COLS + BF_COLS
METRICS = ('miou', 'iou_bg', 'iou_crop', 'iou_weed', 'bf1_crop', 'bf1_weed', 'bf1_fg')


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def split_hash():
  d = SRC / 'datasets' / 'weedsgalore' / 'splits'
  h = hashlib.sha256()
  for n in ('train.txt', 'val.txt', 'test.txt'):
    h.update((d / n).read_bytes())
  return h.hexdigest()[:16]


def source_commit():
  try:
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SRC,
                                   stderr=subprocess.DEVNULL).decode().strip()
  except Exception:
    return 'unknown'


# ---------------------------------------------------------------------------------------------
# audit + model
# ---------------------------------------------------------------------------------------------

def audit_run(a):
  """Check run_config.json against the requested arm BEFORE loading any weights."""
  run_dir = Path(a.run_dir)
  cfg = json.loads((run_dir / 'run_config.json').read_text())
  fl = cfg['flags']
  errs = []

  def need(key, want):
    if fl.get(key) != want:
      errs.append(f'flags.{key}={fl.get(key)!r}, expected {want!r}')
  need('seed', a.seed)
  need('in_channels', 5)
  need('num_classes', 3)
  if a.arch == 'segformer':
    need('segformer', True)
    need('backbone', a.backbone)
    need('ccmc', False)
    if a.llr_source == 'baseline':
      need('use_low_level_refine', False)
    else:
      need('use_low_level_refine', True)
      need('llr_source', a.llr_source)
  else:
    for k in ('segformer', 'unet', 'spectral_guided', 'use_attention', 'ccmc', 'dlv3p_do',
              'use_low_level_refine'):
      need(k, False)
  if not fl.get('ema_decay'):
    errs.append('ema_decay is 0: final_ema.pth would not be an EMA checkpoint')
  cur_split = split_hash()
  if cfg.get('split_hash') != cur_split:
    errs.append(f'split_hash run={cfg.get("split_hash")} current={cur_split}')
  if a.expected_split_hash and cur_split != a.expected_split_hash:
    errs.append(f'split_hash current={cur_split} expected={a.expected_split_hash}')
  if errs:
    raise SystemExit('RUN AUDIT FAILED (checkpoint not loaded):\n  ' + '\n  '.join(errs))
  return cfg


def build_model(a, device):
  import torch
  import torch.nn as nn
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
  state = torch.load(Path(a.run_dir) / 'final_ema.pth', map_location='cpu', weights_only=False)
  if isinstance(state, dict) and 'model' in state and 'optimizer' in state:
    state = state['model']
  state = {k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}
  net.load_state_dict(state, strict=True)
  return net.to(device).eval()


# ---------------------------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------------------------

def _transform(x, k, flip):
  import torch
  if flip:
    x = torch.flip(x, dims=(3,))
  return torch.rot90(x, k, dims=(2, 3))


def _inverse(x, k, flip):
  import torch
  x = torch.rot90(x, -k, dims=(2, 3))
  return torch.flip(x, dims=(3,)) if flip else x


def predict(net, x, tta):
  import torch
  views = [(0, False)] if tta == 'none' else D4
  total = None
  with torch.no_grad():
    for k, f in views:
      out = _inverse(net(_transform(x, k, f)).float(), k, f)
      total = out if total is None else total + out
  return (total / len(views)).argmax(1)[0].cpu().numpy().astype(np.int64)


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------

def valid_mask(gt, ignore_index):
  v = (gt >= 0) & (gt < NUM_CLASSES)
  return v & (gt != ignore_index) if ignore_index >= 0 else v


def confusion(pred, gt, valid):
  idx = NUM_CLASSES * gt[valid] + pred[valid]
  return np.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def inner_boundary(mask):
  from scipy.ndimage import binary_erosion
  return mask & ~binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=1)


def make_ignore_zone(valid):
  """Cell 17: points within BF1_TOL+1 px (3x3 erosion iterations) of an ignore pixel are excluded."""
  from scipy.ndimage import binary_erosion
  if valid.all():
    return None
  safe = binary_erosion(valid, structure=np.ones((3, 3), dtype=bool),
                        iterations=BF1_TOL + 1, border_value=1)
  return ~safe


def boundary_counts(pred_mask, gt_mask, ignore_zone):
  """(matched_pred, n_pred, matched_gt, n_gt); boundary points inside ignore_zone are dropped."""
  from scipy.ndimage import distance_transform_edt
  bp, bg = inner_boundary(pred_mask), inner_boundary(gt_mask)
  if ignore_zone is not None:
    bp, bg = bp & ~ignore_zone, bg & ~ignore_zone
  n_p, n_g = int(bp.sum()), int(bg.sum())
  if not n_p or not n_g:
    return 0, n_p, 0, n_g
  m_p = int((distance_transform_edt(~bg)[bp] <= BF1_TOL).sum())
  m_g = int((distance_transform_edt(~bp)[bg] <= BF1_TOL).sum())
  return m_p, n_p, m_g, n_g


def metrics_from_stats(v):
  """v: vector over STAT_COLS (pooled). Returns dict of metrics in [0,1]; nan when undefined."""
  cm = np.asarray(v[:9], dtype=float).reshape(3, 3)
  union = cm.sum(0) + cm.sum(1) - np.diag(cm)
  iou = np.where(union > 0, np.diag(cm) / np.maximum(union, 1), np.nan)
  out = {'miou': float(np.mean(iou)), 'iou_bg': float(iou[0]), 'iou_crop': float(iou[1]), 'iou_weed': float(iou[2])}
  for name, off in (('crop', 9), ('weed', 13)):
    mp, npd, mg, ng = v[off:off + 4]
    if npd > 0 and ng > 0:
      p, r = mp / npd, mg / ng
      out[f'bf1_{name}'] = float(2 * p * r / (p + r)) if p + r > 0 else 0.0
    else:
      out[f'bf1_{name}'] = float('nan')
  out['bf1_fg'] = (out['bf1_crop'] + out['bf1_weed']) / 2
  return out


def size_bin(area):
  return 0 if area <= SIZE_EDGES[0] else 1 if area <= SIZE_EDGES[1] else 2


# ---------------------------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------------------------

def run_eval(a):
  import torch
  from datasets import WeedsGaloreDataset
  out_dir = Path(a.out_dir)
  if 'llr_revision' in out_dir.parts:
    raise SystemExit('refusing to write into results/llr_revision (read-only evidence)')
  cfg = audit_run(a)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  net = build_model(a, device)
  n_params = sum(p.numel() for p in net.parameters())
  if a.expect_params and n_params != a.expect_params:
    raise SystemExit(f'param count {n_params} != expected {a.expect_params}')
  ckpt_sha = sha256(Path(a.run_dir) / 'final_ema.pth')
  ds = WeedsGaloreDataset(dataset_path=a.dataset_path, dataset_size=None, in_bands=5,
                          num_classes=NUM_CLASSES, is_training=False, split=a.split,
                          augmentation=False)
  names = [str(n) for n in ds.img_list]
  commit = source_commit()
  arm_dir = out_dir / a.arm
  arm_dir.mkdir(parents=True, exist_ok=True)
  for tta in a.tta.split(','):
    prefix = arm_dir / f'seed{a.seed}_{tta}'
    outputs = [Path(f'{prefix}_per_image.csv'), Path(f'{prefix}_instances.csv'),
               Path(f'{prefix}_summary.json')]
    if any(p.exists() for p in outputs):
      raise SystemExit(f'refusing to overwrite existing output: {prefix}_*')
    img_rows, inst_rows = [], []
    for i, name in enumerate(names):
      img, _, gt = ds[i]
      x = torch.as_tensor(np.asarray(img), dtype=torch.float32)[None].to(device)
      gt = np.asarray(gt).astype(np.int64)
      pred = predict(net, x, tta)
      assert pred.shape == gt.shape, (name, pred.shape, gt.shape)
      valid = valid_mask(gt, a.ignore_index)
      ignore_zone = make_ignore_zone(valid)
      cm = confusion(pred, gt, valid)
      row = {'arm': a.arm, 'seed': a.seed, 'tta': tta, 'image_idx': i, 'name': name,
             'date': name[:10]}
      row.update({c: int(cm.reshape(-1)[j]) for j, c in enumerate(CM_COLS)})
      for cname, c in (('crop', 1), ('weed', 2)):
        counts = boundary_counts((pred == c) & valid, (gt == c) & valid, ignore_zone)
        row.update({f'bf_{cname}_{k}': v for k, v in zip(('mp', 'np', 'mg', 'ng'), counts)})
      imap = load_instance_map(a.dataset_path, name)
      if imap is None:
        raise SystemExit(f'no official instance annotation for {name}; no connected-component '
                         'fallback is allowed on WeedsGalore')
      weed = (gt == 2) & valid
      ids = np.where(weed, imap, 0)
      row['weed_px_without_instance'] = int((weed & (ids == 0)).sum())
      for iid in np.unique(ids[ids > 0]):
        region = ids == iid
        area = int(region.sum())
        inst_rows.append({'arm': a.arm, 'seed': a.seed, 'tta': tta, 'image_idx': i, 'name': name,
                          'date': name[:10], 'instance_id': int(iid), 'area': area,
                          'size_bin': BIN_NAMES[size_bin(area)],
                          'pixel_recall': float((pred[region] == 2).mean())})
      img_rows.append(row)
    df, idf = pd.DataFrame(img_rows), pd.DataFrame(inst_rows)
    pooled = df[STAT_COLS].sum().to_numpy()
    m = metrics_from_stats(pooled)
    size = {b: {'n': int((idf.size_bin == b).sum()),
                'macro_recall': (float(idf.loc[idf.size_bin == b, 'pixel_recall'].mean())
                                 if (idf.size_bin == b).any() else None)} for b in BIN_NAMES}
    summary = {
        'arm': a.arm, 'seed': a.seed, 'tta': tta, 'arch': a.arch, 'llr_source': a.llr_source,
        'backbone': a.backbone, 'split': a.split, 'n_images': len(names), 'precision': 'fp32',
        'tta_aggregation': 'mean_logits' if tta == 'd4' else 'none', 'params': n_params,
        'metrics': m, 'size_recall': size,
        'orphan_weed_pixels': int(df['weed_px_without_instance'].sum()),
        'ckpt_sha256': ckpt_sha, 'split_hash': cfg['split_hash'], 'train_git_commit': cfg.get('env', {}).get('git_commit'),
        'eval_source_commit': commit, 'run_config_flags_sha256': hashlib.sha256(
            json.dumps(cfg['flags'], sort_keys=True, default=str).encode()).hexdigest(),
        'status': 'exploratory_previously_exposed' if a.split == 'test' else 'dev'}
    df.to_csv(outputs[0], index=False)
    idf.to_csv(outputs[1], index=False)
    outputs[2].write_text(json.dumps(summary, indent=2))
    print(a.arm, a.seed, tta, {k: round(v * 100, 3) for k, v in m.items()}, flush=True)
    if a.expect_miou is not None:
      ok = abs(m['miou'] * 100 - a.expect_miou) <= a.tol
      print('REPRODUCTION', 'OK' if ok else 'MISMATCH', f'{m["miou"] * 100:.3f} vs {a.expect_miou}')
      if not ok:
        sys.exit(1)


# ---------------------------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------------------------

def load_arm(arm_dir, tta):
  """-> seeds (S,), names (N,), stats (S, N, len(STAT_COLS))."""
  files = sorted(glob.glob(str(Path(arm_dir) / f'seed*_{tta}_per_image.csv')),
                 key=lambda f: int(Path(f).name.split('_')[0][4:]))
  if not files:
    raise SystemExit(f'no per-image CSV in {arm_dir} for tta={tta}')
  seeds, names, stats = [], None, []
  for f in files:
    df = pd.read_csv(f).sort_values('image_idx')
    if names is None:
      names = df['name'].tolist()
    elif df['name'].tolist() != names:
      raise SystemExit(f'image order differs in {f}')
    seeds.append(int(df['seed'].iloc[0]))
    stats.append(df[STAT_COLS].to_numpy(dtype=np.int64))
  return np.array(seeds), names, np.stack(stats)


def run_bootstrap(a):
  sa, na, ta = load_arm(a.a, a.tta)
  sb, nb, tb = load_arm(a.b, a.tta)
  if list(sa) != list(sb) or na != nb:
    raise SystemExit('arms must have identical seeds and image order for the paired bootstrap')
  S, N = ta.shape[:2]
  if list(sa) != [0, 1, 2, 3, 4] or N != 26 or len(set(na)) != N:
    raise SystemExit(f'expected seeds 0-4 and 26 unique images, got seeds {list(sa)}, N={N}, '
                     f'unique={len(set(na))}')
  gt_a = ta[..., :9].reshape(S, N, 3, 3).sum(3)
  gt_b = tb[..., :9].reshape(S, N, 3, 3).sum(3)
  if not (np.array_equal(gt_a, gt_b) and (gt_a == gt_a[:1]).all()):
    raise SystemExit('ground-truth pixel counts differ between arms/seeds')
  dates = np.array([n[:10] for n in na])
  udates = np.unique(dates)
  B = a.n_boot
  if a.indices:
    with np.load(a.indices, allow_pickle=True) as z:
      keys = list(z.keys())
      for k in ('seed_indices', 'image_indices', 'image_names'):
        if k not in z:
          raise SystemExit(f'{a.indices} lacks {k!r}; keys: {keys}')
      seed_idx, img_idx = z['seed_indices'], z['image_indices']
      if [str(n) for n in z['image_names']] != na:
        raise SystemExit('image order in indices NPZ differs from the evaluated images')
      date_idx = z['date_indices'] if 'date_indices' in z else None
    if seed_idx.ndim != 2 or img_idx.ndim != 2 or seed_idx.shape[1] != S or img_idx.shape[1] != N:
      raise SystemExit(f'NPZ shapes seed {seed_idx.shape} / image {img_idx.shape} != (B,{S}) / (B,{N})')
    if seed_idx.min() < 0 or img_idx.min() < 0:
      raise SystemExit('NPZ contains negative indices')
    if seed_idx.shape[0] < B or img_idx.shape[0] < B:
      raise SystemExit(f'NPZ has {seed_idx.shape[0]}/{img_idx.shape[0]} draws < n_boot={B}')
    seed_idx, img_idx = seed_idx[:B], img_idx[:B]
    if seed_idx.max() >= S or img_idx.max() >= N:
      raise SystemExit('NPZ indices out of range for the evaluated seeds/images')
  else:
    rng = np.random.RandomState(a.seed)
    seed_idx = rng.randint(0, S, size=(B, S))
    img_idx = rng.randint(0, N, size=(B, N))
    date_idx = None
  date_source = 'NPZ date_indices'
  if date_idx is None:
    date_source = 'regenerated (NOT identical to Cell 18; do not claim exact reproduction)'
    date_idx = np.random.RandomState(a.seed + 1).randint(0, len(udates), size=(B, len(udates)))
  date_members = [np.nonzero(dates == d)[0] for d in udates]

  def arm_metrics(t, s_ids, i_ids):
    pooled = t[np.ix_(s_ids, i_ids)].sum(1)  # (S', stats)
    ms = [metrics_from_stats(p) for p in pooled]
    return {k: np.mean([m[k] for m in ms]) for k in METRICS}

  def run(mode):
    diffs = {k: np.full(B, np.nan) for k in METRICS}
    for b in range(B):
      i_ids = (img_idx[b] if mode == 'image' else
               np.concatenate([date_members[j] for j in date_idx[b]]))
      ma, mb = arm_metrics(ta, seed_idx[b], i_ids), arm_metrics(tb, seed_idx[b], i_ids)
      for k in METRICS:
        diffs[k][b] = ma[k] - mb[k]
    full_s, full_i = np.arange(S), np.arange(N)
    pa, pb = arm_metrics(ta, full_s, full_i), arm_metrics(tb, full_s, full_i)
    res = {}
    for k in METRICS:
      d = diffs[k]
      ok = d[np.isfinite(d)]
      res[k] = {'delta_pp': float((pa[k] - pb[k]) * 100), 'n_valid': int(ok.size),
                'n_invalid_excluded': int(B - ok.size),
                'ci95_pp': ([float(np.percentile(ok, 2.5) * 100), float(np.percentile(ok, 97.5) * 100)]
                            if ok.size else None)}
    return res
  out = {'a': a.a, 'b': a.b, 'tta': a.tta, 'seeds': sa.tolist(), 'n_images': N,
         'n_boot': B, 'date_indices_source': date_source, 'units': 'delta in percentage points',
         'indices': a.indices or f'generated RandomState({a.seed})',
         'primary_seed_image': run('image'), 'date_cluster_seed': run('date'),
         'note': 'seed and image (or date) resampled jointly; seeds x images are not independent; '
                 'no multiple-comparison correction; test split exploratory'}
  p = Path(a.out)
  if p.exists():
    raise SystemExit(f'refusing to overwrite {p}')
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(out, indent=2))
  print(json.dumps({k: out[k]['miou'] for k in ('primary_seed_image', 'date_cluster_seed')}, indent=2))


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  e = sub.add_parser('eval')
  e.add_argument('--arm', required=True)
  e.add_argument('--seed', type=int, required=True)
  e.add_argument('--arch', choices=['segformer', 'deeplabv3plus'], default='segformer')
  e.add_argument('--llr_source', default='raw',
                 choices=['raw', 'none', 'f1', 'encoder_h2', 'raw_rgb', 'baseline'])
  e.add_argument('--backbone', default='b2')
  e.add_argument('--run_dir', required=True, help='contains run_config.json and final_ema.pth')
  e.add_argument('--dataset_path', required=True)
  e.add_argument('--split', default='test')
  e.add_argument('--tta', default='none,d4')
  e.add_argument('--out_dir', required=True)
  e.add_argument('--ignore_index', type=int, default=-1)
  e.add_argument('--expected_split_hash', default='675667edf3f35f16')
  e.add_argument('--expect_params', type=int, default=0)
  e.add_argument('--expect_miou', type=float, default=None, help='percent; reproduction check')
  e.add_argument('--tol', type=float, default=0.01)
  b = sub.add_parser('bootstrap')
  b.add_argument('--a', required=True, help='arm output dir (A in A-B)')
  b.add_argument('--b', required=True, help='arm output dir (B, e.g. Raw)')
  b.add_argument('--tta', default='none', choices=['none', 'd4'])
  b.add_argument('--out', required=True)
  b.add_argument('--n_boot', type=int, default=10000)
  b.add_argument('--seed', type=int, default=2027)
  b.add_argument('--indices', default='', help='bootstrap_resampling_indices.npz from Cell 18')
  a = ap.parse_args()
  run_eval(a) if a.cmd == 'eval' else run_bootstrap(a)


if __name__ == '__main__':
  main()
