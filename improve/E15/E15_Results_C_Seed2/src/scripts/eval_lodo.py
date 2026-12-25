"""LODO evaluator for the Q2 plan. Not run locally. Reuses the frozen Cell 17 metric code
(confusion with ignore mask, inner-boundary BF1 with erosion ignore zone, D4 flip->rot mean logits,
official-instance recall; no connected-component fallback) from llr_extension_eval(_new).py.

  python src/scripts/eval_lodo.py eval --config configs/lodo_q2.json --arm raw_msi \
      --fold lodo_2023-05-25 --seed 0 --dataset_path <root> --out_dir <new dir> [--tta none,d4]

Checks BEFORE loading weights: run_config.json (fold_id, seed, arm flags, split hash against the
fold manifest, norm_stats hash), best_val.pth SHA256 against run_summary.json. E3 baselines are
rebuilt from the config/lodo_q2.json packaged with the batch (resolve_baseline_lock: its
baselines[kind] must equal the entry recorded in run_config.json), then best_val.pth is loaded with
strict=True. The held-out date is
evaluated once per run; its images must not appear in the fold's train/val lists. Existing outputs are
never overwritten and results/llr_revision is never written.
Outputs: <out_dir>/<arm>/<fold>/seed<S>_<tta>_{per_image,instances}.csv + _summary.json
(confusion counts, BF1 counts, instance recall, checkpoint SHA256, split manifest SHA256, source commit).
The CSVs hold counts, so any pooled/macro statistic can be recomputed (report_lodo.py).
"""
import argparse
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

try:
  import llr_extension_eval_new as core
except ImportError:  # after `git mv ..._new.py llr_extension_eval.py`
  import llr_extension_eval as core
_NEED = ('STAT_COLS', 'CM_COLS', 'METRICS', 'source_commit', 'predict', 'confusion', 'boundary_counts',
         'metrics_from_stats', 'make_ignore_zone', 'valid_mask', 'size_bin', 'BIN_NAMES', 'sha256')
_missing = [n for n in _NEED if not hasattr(core, n)]
if _missing:
  raise SystemExit(f'evaluator module {core.__name__} lacks {_missing}: old llr_extension_eval.py still present?')
from ccmc_metrics import load_instance_map

CKPT = 'best_val.pth'
NON_FLAG_KEYS = {'needs_ckpt_resnet', 'needs_baseline_weights'}
PACKAGED_CONFIG = Path('config') / 'lodo_q2.json'


def resolve_baseline_lock(run, run_dir, explicit=''):
  """Config that builds an E3 baseline in a NEW session: --baseline_lock if given, else the
  config/lodo_q2.json packaged with the batch (searched upwards from the run dir), else the
  training-time path if it still exists. Its baselines[kind] entry must equal the entry recorded
  in run_config.json at training time."""
  kind = run['flags']['journal_baseline']
  candidates = [Path(explicit)] if explicit else [p / PACKAGED_CONFIG for p in list(run_dir.resolve().parents)[:6]]
  if not explicit and run['flags'].get('baseline_lock'):
    candidates.append(Path(run['flags']['baseline_lock']))
  recorded = ((run.get('journal_baseline') or {}).get('lock') or {}).get('entry')
  for cand in candidates:
    if not cand.is_file():
      continue
    entry = json.loads(cand.read_text()).get('baselines', {}).get(kind)
    if recorded is not None and entry != recorded:
      raise SystemExit(f'{cand}: baselines.{kind} differs from the entry recorded in run_config.json '
                       '(not the config this checkpoint was trained with)')
    if recorded is None:
      print(f'WARNING: run_config.json has no recorded lock entry; using {cand} unverified', flush=True)
    return cand, entry
  raise SystemExit(f'no config for baseline {kind!r}: looked for {[str(c) for c in candidates]}; '
                   'pass --baseline_lock <batch>/config/lodo_q2.json')


def lines(path):
  return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def fold_split_hash(split_dir):
  h = hashlib.sha256()
  for n in ('train.txt', 'val.txt', 'test.txt'):
    h.update((Path(split_dir) / n).read_bytes())
  return h.hexdigest()[:16]


def audit(cfg, arm, fold, seed, run_dir, splits_root):
  run = json.loads((run_dir / 'run_config.json').read_text())
  fl = run['flags']
  errs = []
  for k, v in cfg['arms'][arm].items():
    if k not in NON_FLAG_KEYS and fl.get(k) != v:
      errs.append(f'flags.{k}={fl.get(k)!r}, expected {v!r}')
  if fl.get('seed') != seed:
    errs.append(f'seed {fl.get("seed")} != {seed}')
  if fl.get('fold_id') != fold or run.get('fold_id') != fold:
    errs.append(f'fold_id {fl.get("fold_id")} != {fold}')
  split_dir = Path(splits_root) / fold
  manifest = json.loads((split_dir / 'manifest.json').read_text())
  for name in ('train', 'val', 'test'):
    if core.sha256(split_dir / f'{name}.txt') != manifest['sha256'][name]:
      errs.append(f'{name}.txt hash differs from manifest')
  tr, va, te = (set(lines(split_dir / f'{n}.txt')) for n in ('train', 'val', 'test'))
  if tr & te or va & te or tr & va:
    errs.append('split lists overlap')
  if {i[:10] for i in te} != {manifest['test_date']} or any(i[:10] == manifest['test_date'] for i in tr | va):
    errs.append('held-out date leaks into train/val or test spans several dates')
  if run.get('split_hash') != fold_split_hash(split_dir):
    errs.append('run split_hash != hash of this fold manifest')
  if fl.get('input_norm') == 'zscore':
    ns = Path(fl['norm_stats'])
    if not ns.exists() or core.sha256(ns) != run.get('norm_stats_sha256'):
      errs.append('norm_stats missing or changed since training')
  if not fl.get('ema_decay') or fl.get('best_ckpt_source') != cfg['checkpoint_rule']['best_ckpt_source']:
    errs.append('checkpoint rule differs from config (ema_decay / best_ckpt_source)')
  summary = json.loads((run_dir / 'run_summary.json').read_text())
  ck_sha = core.sha256(run_dir / CKPT)
  if summary.get('best_val_sha256') != ck_sha:
    errs.append(f'{CKPT} sha256 differs from run_summary')
  if errs:
    raise SystemExit('RUN AUDIT FAILED (checkpoint not loaded):\n  ' + '\n  '.join(errs))
  return run, manifest, ck_sha


def build_net(fl, device, baseline_lock=None):
  if fl.get('journal_baseline', 'none') != 'none':
    from nets.journal_baselines import build_baseline, set_lock_path
    set_lock_path(str(baseline_lock))
    net = build_baseline(fl['journal_baseline'], in_channels=fl.get('in_channels', 5),
                         num_classes=fl.get('num_classes', 3), pretrained=False)
  elif fl.get('segformer'):
    from ccmc_common import build_model
    net = build_model(Namespace(**fl))
  else:
    import torch.nn as nn
    from nets import deeplabv3plus_resnet50
    net = deeplabv3plus_resnet50(num_classes=3, pretrained_backbone=False)
    net.backbone.conv1 = nn.Conv2d(5, net.backbone.conv1.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
  return net.to(device).eval()


def run_eval(a):
  import torch
  from datasets import WeedsGaloreDataset
  cfg = json.loads(Path(a.config).read_text())
  if a.arm not in cfg['arms']:
    raise SystemExit(f'unknown arm {a.arm}')
  out_dir = Path(a.out_dir)
  if 'llr_revision' in out_dir.parts:
    raise SystemExit('refusing to write into results/llr_revision')
  splits_root = a.splits_root or cfg['splits_root']
  run_dir = Path(a.runs_root or cfg['runs_root']) / a.arm / a.fold / f'seed{a.seed}'
  run, manifest, ck_sha = audit(cfg, a.arm, a.fold, a.seed, run_dir, splits_root)
  fl = run['flags']
  lock_path = None
  if fl.get('journal_baseline', 'none') != 'none':
    lock_path, _ = resolve_baseline_lock(run, run_dir, a.baseline_lock)
    print(f'baseline lock: {lock_path}', flush=True)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  net = build_net(fl, device, lock_path)
  state = torch.load(run_dir / CKPT, map_location='cpu', weights_only=False)
  state = {k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}
  net.load_state_dict(state, strict=True)
  n_params = sum(p.numel() for p in net.parameters())
  norm_stats = json.loads(Path(fl['norm_stats']).read_text()) if fl.get('input_norm') == 'zscore' else None
  ds = WeedsGaloreDataset(dataset_path=a.dataset_path, dataset_size=None, in_bands=5, num_classes=3,
                          is_training=False, split=a.split, augmentation=False,
                          split_dir=str(Path(splits_root) / a.fold), norm_stats=norm_stats)
  names = [str(n) for n in ds.img_list]
  commit = core.source_commit()
  # validation replay (E0 sanity) goes to its own subtree so reports never mix it with test results
  fold_dir = out_dir / ('val_replay' if a.split == 'val' else '.') / a.arm / a.fold
  fold_dir.mkdir(parents=True, exist_ok=True)
  for tta in a.tta.split(','):
    prefix = fold_dir / f'seed{a.seed}_{tta}'
    outs = [Path(f'{prefix}_per_image.csv'), Path(f'{prefix}_instances.csv'), Path(f'{prefix}_summary.json')]
    if any(p.exists() for p in outs):
      raise SystemExit(f'refusing to overwrite {prefix}_*')
    img_rows, inst_rows = [], []
    for i, name in enumerate(names):
      img, _, gt = ds[i]
      x = torch.as_tensor(np.asarray(img), dtype=torch.float32)[None].to(device)
      gt = np.asarray(gt).astype(np.int64)
      pred = core.predict(net, x, tta)
      assert pred.shape == gt.shape, (name, pred.shape, gt.shape)
      valid = core.valid_mask(gt, a.ignore_index)
      zone = core.make_ignore_zone(valid)
      cm = core.confusion(pred, gt, valid)
      row = {'arm': a.arm, 'fold': a.fold, 'seed': a.seed, 'tta': tta, 'image_idx': i, 'name': name, 'date': name[:10]}
      row.update({c: int(cm.reshape(-1)[j]) for j, c in enumerate(core.CM_COLS)})
      for cname, c in (('crop', 1), ('weed', 2)):
        counts = core.boundary_counts((pred == c) & valid, (gt == c) & valid, zone)
        row.update({f'bf_{cname}_{k}': v for k, v in zip(('mp', 'np', 'mg', 'ng'), counts)})
      imap = load_instance_map(a.dataset_path, name)
      if imap is None:
        raise SystemExit(f'no official instance annotation for {name}; no connected-component fallback on WeedsGalore')
      weed = (gt == 2) & valid
      ids = np.where(weed, imap, 0)
      for iid in np.unique(ids[ids > 0]):
        region = ids == iid
        area = int(region.sum())
        inst_rows.append({'arm': a.arm, 'fold': a.fold, 'seed': a.seed, 'tta': tta, 'image_idx': i, 'name': name,
                          'date': name[:10], 'instance_id': int(iid), 'area': area,
                          'size_bin': core.BIN_NAMES[core.size_bin(area)],
                          'pixel_recall': float((pred[region] == 2).mean())})
      img_rows.append(row)
    df, idf = pd.DataFrame(img_rows), pd.DataFrame(inst_rows)
    m = core.metrics_from_stats(df[core.STAT_COLS].sum().to_numpy())
    summary = {'arm': a.arm, 'fold': a.fold, 'seed': a.seed, 'tta': tta, 'n_images': len(names), 'params': n_params,
               'checkpoint': CKPT, 'ckpt_sha256': ck_sha, 'metrics': m,
               'split_manifest_sha256': manifest['sha256'], 'group_source': manifest['group_source'],
               'train_git_commit': run.get('env', {}).get('git_commit'), 'eval_source_commit': commit,
               'tta_aggregation': 'mean_logits' if tta == 'd4' else 'none', 'precision': 'fp32',
               'role': 'primary' if tta == 'none' else 'secondary', 'split': a.split,
               'baseline_lock': None if lock_path is None else {'path': str(lock_path),
                                                                'sha256': core.sha256(lock_path)},
               'run_summary_val_keys': {k: v for k, v in json.loads((run_dir / 'run_summary.json').read_text()).items()
                                        if 'val' in k.lower() or 'miou' in k.lower()}}
    df.to_csv(outs[0], index=False)
    idf.to_csv(outs[1], index=False)
    outs[2].write_text(json.dumps(summary, indent=2))
    print(a.arm, a.fold, a.seed, tta, {k: round(v * 100, 3) for k, v in m.items()}, flush=True)


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  e = sub.add_parser('eval')
  e.add_argument('--config', default='configs/lodo_q2.json')
  e.add_argument('--arm', required=True)
  e.add_argument('--fold', required=True)
  e.add_argument('--seed', type=int, required=True)
  e.add_argument('--dataset_path', required=True)
  e.add_argument('--out_dir', required=True)
  e.add_argument('--splits_root', default='')
  e.add_argument('--runs_root', default='')
  e.add_argument('--baseline_lock', default='',
                 help='E3 baselines: config/lodo_q2.json packaged with the batch (default: searched upwards '
                      'from the run dir, then the training-time path)')
  e.add_argument('--tta', default='none,d4')
  e.add_argument('--ignore_index', type=int, default=-1)
  e.add_argument('--split', default='test', choices=['test', 'val'],
                 help='val = replay check for E0: reload best_val.pth and compare with the training-time val mIoU')
  run_eval(ap.parse_args())


if __name__ == '__main__':
  main()
