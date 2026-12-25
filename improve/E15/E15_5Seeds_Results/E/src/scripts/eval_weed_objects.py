"""E7: weed object counting / detection on a LODO held-out date. Not run locally.

Predicted weed pixels -> connected components (8-neighbour, min area --min_area). GT objects are the
OFFICIAL WeedsGalore instances (no connected-component fallback for GT). One-to-one greedy matching by
IoU at 0.5 (primary) and 0.25 (sensitivity). Reports per-image count error, object precision/recall/F1.
Reuses the run audit and checkpoint loading of eval_lodo.py. Never overwrites; never writes to llr_revision.

  python src/scripts/eval_weed_objects.py --arm raw_msi --fold lodo_2023-05-25 --seed 0 \
      --dataset_path <WeedsGalore root> --out_dir <new dir>
"""
import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import ndimage

import eval_lodo as E
from ccmc_metrics import load_instance_map

THRESHOLDS = (0.5, 0.25)
SMALL_MAX = 45  # small-weed bin of the paper (<=45 px)


def match(pred_lab, gt_lab, thr):
  """Greedy one-to-one matching by descending IoU. Returns (tp, n_pred, n_gt)."""
  pids = np.unique(pred_lab[pred_lab > 0])
  gids = np.unique(gt_lab[gt_lab > 0])
  pairs = []
  best = {int(g): 0.0 for g in gids}
  for g in gids:
    gm = gt_lab == g
    for p in np.unique(pred_lab[gm & (pred_lab > 0)]):
      pm = pred_lab == p
      iou = (gm & pm).sum() / (gm | pm).sum()
      best[int(g)] = max(best[int(g)], float(iou))
      if iou >= thr:
        pairs.append((iou, p, g))
  pairs.sort(reverse=True)
  up, ug, tp = set(), set(), 0
  for _, p, g in pairs:
    if p not in up and g not in ug:
      up.add(p), ug.add(g)
      tp += 1
  return tp, len(pids), len(gids), best, ug


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--config', default='configs/lodo_q2.json')
  ap.add_argument('--arm', required=True)
  ap.add_argument('--fold', required=True)
  ap.add_argument('--seed', type=int, required=True)
  ap.add_argument('--dataset_path', required=True)
  ap.add_argument('--out_dir', required=True)
  ap.add_argument('--splits_root', default='')
  ap.add_argument('--runs_root', default='')
  ap.add_argument('--baseline_lock', default='', help='E3 baselines: packaged <batch>/config/lodo_q2.json '
                  '(default: searched upwards from the run dir)')
  ap.add_argument('--min_area', type=int, default=0, help='0 = no filtering (primary); 10 = sensitivity')
  ap.add_argument('--tta', default='none', choices=['none', 'd4'])
  ap.add_argument('--ignore_index', type=int, default=-1)
  a = ap.parse_args()
  import torch
  from datasets import WeedsGaloreDataset
  cfg = json.loads(Path(a.config).read_text())
  out = Path(a.out_dir)
  if 'llr_revision' in out.parts:
    raise SystemExit('refusing to write into results/llr_revision')
  target = out / a.arm / a.fold / f'seed{a.seed}_{a.tta}_objects.csv'
  if target.exists():
    raise SystemExit(f'refusing to overwrite {target}')
  splits_root = a.splits_root or cfg['splits_root']
  run_dir = Path(a.runs_root or cfg['runs_root']) / a.arm / a.fold / f'seed{a.seed}'
  run, manifest, ck_sha = E.audit(cfg, a.arm, a.fold, a.seed, run_dir, splits_root)
  fl = run['flags']
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  lock_path = None
  if fl.get('journal_baseline', 'none') != 'none':
    lock_path, _ = E.resolve_baseline_lock(run, run_dir, a.baseline_lock)
  net = E.build_net(fl, device, lock_path)
  state = torch.load(run_dir / E.CKPT, map_location='cpu', weights_only=False)
  net.load_state_dict({k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}, strict=True)
  norm = json.loads(Path(fl['norm_stats']).read_text()) if fl.get('input_norm') == 'zscore' else None
  ds = WeedsGaloreDataset(dataset_path=a.dataset_path, dataset_size=None, in_bands=5, num_classes=3,
                          is_training=False, split='test', augmentation=False,
                          split_dir=str(Path(splits_root) / a.fold), norm_stats=norm)
  rows = []
  for i, name in enumerate(str(n) for n in ds.img_list):
    img, _, gt = ds[i]
    gt = np.asarray(gt).astype(np.int64)
    x = torch.as_tensor(np.asarray(img), dtype=torch.float32)[None].to(device)
    pred = E.core.predict(net, x, a.tta)
    imap = load_instance_map(a.dataset_path, name)
    if imap is None:
      raise SystemExit(f'no official instance annotation for {name}; no connected-component fallback for GT')
    valid = E.core.valid_mask(gt, a.ignore_index)
    gt_lab = np.where((gt == 2) & valid, imap, 0)
    pred_lab, _ = ndimage.label((pred == 2) & valid, structure=np.ones((3, 3)))
    sizes = np.bincount(pred_lab.ravel())
    if a.min_area > 0:
      pred_lab[np.isin(pred_lab, np.where(sizes < a.min_area)[0])] = 0
    row = {'arm': a.arm, 'fold': a.fold, 'seed': a.seed, 'tta': a.tta, 'name': name, 'date': name[:10],
           'min_area': a.min_area}
    areas = {int(g): int((gt_lab == g).sum()) for g in np.unique(gt_lab[gt_lab > 0])}
    for thr in THRESHOLDS:
      tp, npred, ngt, best, ug = match(pred_lab, gt_lab, thr)
      small = [g for g, ar in areas.items() if ar <= SMALL_MAX]
      row.update({f'tp_{thr}': tp, 'n_pred': npred, 'n_gt': ngt,
                  f'small_gt_{thr}': len(small), f'small_tp_{thr}': sum(g in ug for g in small),
                  f'sum_best_iou_{thr}': float(sum(best.values()))})
    rows.append(row)
  df = pd.DataFrame(rows)
  target.parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(target, index=False)
  tot = df[['n_pred', 'n_gt'] + [c for c in df.columns if c.startswith(('tp_', 'small_', 'sum_best'))]].sum()
  summary = {'arm': a.arm, 'fold': a.fold, 'seed': a.seed, 'ckpt_sha256': ck_sha, 'min_area': a.min_area,
             'count_mae': float((df.n_pred - df.n_gt).abs().mean()), 'count_bias': float((df.n_pred - df.n_gt).mean())}
  for t in THRESHOLDS:
    tp = tot[f'tp_{t}']
    p, r = tp / max(tot.n_pred, 1), tp / max(tot.n_gt, 1)
    summary[f'iou{t}'] = {'precision': float(p), 'recall': float(r), 'f1': float(2 * p * r / (p + r)) if p + r else 0.0,
                          'small_recall_le45px': float(tot[f'small_tp_{t}'] / max(tot[f'small_gt_{t}'], 1)),
                          'n_small_gt': int(tot[f'small_gt_{t}']),
                          'mean_instance_iou': float(tot[f'sum_best_iou_{t}'] / max(tot.n_gt, 1))}
  Path(str(target).replace('_objects.csv', '_objects_summary.json')).write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))


if __name__ == '__main__':
  main()
