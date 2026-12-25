"""Aggregate LODO results (Q2 plan). Not run locally.

  python src/scripts/report_lodo.py --eval_dir <dir with eval_lodo.py outputs> --arm raw_msi \
      --vs no_llr --tta none --out <new json>

Unit of analysis: (held-out date, seed). Primary metric = macro mIoU over the 4 dates (each date's
mIoU is computed from pooled confusion counts of its images); seeds are averaged afterwards.
Paired differences are taken per (date, seed); the CI resamples SEEDS only (4 dates are 4 clusters,
too few for a date bootstrap), and the per-date deltas and the number of dates with delta > 0 are
reported instead of a p-value. No multiple-comparison correction is applied; state this in the paper.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
  import llr_extension_eval_new as core
except ImportError:  # after `git mv ..._new.py llr_extension_eval.py`
  import llr_extension_eval as core
_missing = [n for n in ('STAT_COLS', 'CM_COLS', 'METRICS', 'metrics_from_stats') if not hasattr(core, n)]
if _missing:
  raise SystemExit(f'evaluator module {core.__name__} lacks {_missing}: old llr_extension_eval.py still present?')


def load(eval_dir, arm, tta):
  files = glob.glob(str(Path(eval_dir) / arm / '*' / f'seed*_{tta}_per_image.csv'))
  if not files:
    raise SystemExit(f'no per-image CSV for arm {arm} tta {tta} in {eval_dir}')
  df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
  if df.duplicated(['fold', 'seed', 'name']).any():
    raise SystemExit(f'{arm}: duplicated (fold, seed, image) rows')
  return df


def per_cell(df, metric):
  """-> Series indexed by (fold, seed) with the metric (percent) from pooled counts."""
  rows = {}
  for (fold, seed), g in df.groupby(['fold', 'seed']):
    rows[(fold, seed)] = core.metrics_from_stats(g[core.STAT_COLS].sum().to_numpy())[metric] * 100
  s = pd.Series(rows)
  s.index = pd.MultiIndex.from_tuples(s.index, names=['fold', 'seed'])
  return s


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--eval_dir', required=True)
  ap.add_argument('--arm', required=True)
  ap.add_argument('--vs', required=True)
  ap.add_argument('--tta', default='none', choices=['none', 'd4'])
  ap.add_argument('--metrics', default=','.join(core.METRICS))
  ap.add_argument('--n_boot', type=int, default=10000)
  ap.add_argument('--pilot', action='store_true', help='allow a grid smaller than 4 folds x 5 seeds (not for the paper table)')
  ap.add_argument('--rng_seed', type=int, default=2027)
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  out_path = Path(a.out)
  if out_path.exists():
    raise SystemExit(f'refusing to overwrite {out_path}')
  da, db = load(a.eval_dir, a.arm, a.tta), load(a.eval_dir, a.vs, a.tta)

  def cells(d):
    return set(map(tuple, d[['fold', 'seed']].drop_duplicates().to_numpy()))
  if cells(da) != cells(db):
    raise SystemExit('arms do not cover the same (fold, seed) cells; no partial paired comparison')
  folds = sorted({c[0] for c in cells(da)})
  seeds = sorted({c[1] for c in cells(da)})
  if len(cells(da)) != len(folds) * len(seeds):
    raise SystemExit('incomplete fold x seed grid')
  if not a.pilot and (len(folds) != 4 or len(seeds) != 5):
    raise SystemExit(f'official table needs 4 folds x 5 seeds, found {len(folds)} x {len(seeds)}; use --pilot for partial grids')
  names_a = da.groupby(['fold', 'seed'])['name'].apply(lambda s: tuple(sorted(s)))
  names_b = db.groupby(['fold', 'seed'])['name'].apply(lambda s: tuple(sorted(s)))
  if not names_a.equals(names_b):
    raise SystemExit('image lists differ between arms in at least one (fold, seed) cell')
  ga = da.groupby(['fold', 'seed'])[core.CM_COLS].sum().sum(1)
  gb = db.groupby(['fold', 'seed'])[core.CM_COLS].sum().sum(1)
  if not (ga.values == gb.values).all():
    raise SystemExit('valid-pixel totals differ between arms (different images or masks)')
  rng = np.random.RandomState(a.rng_seed)
  result = {'arm': a.arm, 'vs': a.vs, 'tta': a.tta, 'folds': folds, 'seeds': seeds,
            'units': 'percentage points', 'metrics': {}}
  for metric in a.metrics.split(','):
    ma, mb = per_cell(da, metric), per_cell(db, metric)
    d = (ma - mb).unstack('seed')  # fold x seed
    macro_seed = d.mean(0).to_numpy()  # per-seed macro delta over the dates
    boot = np.array([macro_seed[rng.randint(0, len(seeds), len(seeds))].mean() for _ in range(a.n_boot)])
    per_fold = d.mean(1)
    arm_seed = ma.unstack('seed').mean(0)
    result['metrics'][metric] = {
        'arm_macro_mean': float(arm_seed.mean()),
        'arm_macro_sd_over_seeds': float(arm_seed.std(ddof=1)) if len(seeds) > 1 else None,
        'vs_macro_mean': float(mb.unstack('seed').mean(0).mean()),
        'delta_macro': float(macro_seed.mean()),
        'delta_ci95_seed_bootstrap': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        'delta_per_fold': {k: float(v) for k, v in per_fold.items()},
        'folds_with_delta_gt_0': int((per_fold > 0).sum()), 'n_folds': len(folds)}
  result['note'] = f'seed-level CI only; dates are clusters (n={len(folds)}); no multiple-comparison correction'
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(result, indent=2))
  print(json.dumps({k: (v['delta_macro'], v['delta_ci95_seed_bootstrap']) for k, v in result['metrics'].items()}, indent=2))


if __name__ == '__main__':
  main()
