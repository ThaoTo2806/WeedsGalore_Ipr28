"""Build the leave-one-date-out (LODO) split manifests for the Q2 plan. Not run locally.

  python src/scripts/build_lodo_splits.py --out_dir splits_lodo --dataset_path <root> \
      [--groups_csv scene_groups.csv] [--val_frac 0.2] [--split_seed 2023]

Per fold (test date held out): <out_dir>/<fold_id>/{train,val,test}.txt, manifest.json, norm_stats.json
  * test  = all images of the held-out date
  * val   = ~val_frac of the *groups* of each remaining date (group = scene/origin from --groups_csv
            "id,group"; WITHOUT it every image is its own group and the manifest records
            group_source="image_id" -> only ID/day independence is verified, say so in the paper)
  * train = the rest of the remaining dates
  * norm_stats.json = per-band mean/std from the fold TRAIN list only (E4 z-score), needs --dataset_path
Checks: IDs unique, no overlap between lists, every date present, per-class pixel counts, SHA-256.
Existing outputs are never overwritten. The historical src/datasets/weedsgalore/splits/*.txt are untouched.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS = Path(__file__).resolve().parents[1] / 'datasets' / 'weedsgalore' / 'splits'
EXPECTED_TEST = {'2023-05-25': 48, '2023-05-30': 48, '2023-06-06': 48, '2023-06-15': 12}


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_groups(path, ids):
  if not path:
    return {i: i for i in ids}, 'image_id'
  with open(path, newline='') as f:
    groups = {r[0]: r[1] for r in csv.reader(f) if r}
  missing = [i for i in ids if i not in groups]
  if missing:
    raise SystemExit(f'groups_csv misses {len(missing)} ids, e.g. {missing[:3]}')
  return {i: groups[i] for i in ids}, 'groups_csv'


def band_stats_and_counts(root, names):
  from PIL import Image
  s = np.zeros(5, np.float64)
  s2 = np.zeros(5, np.float64)
  n = 0
  cls = np.zeros(3, np.int64)
  for name in names:
    base = Path(root) / name[:10] / 'images' / name
    arr = np.stack([np.asarray(Image.open(f'{base}_{b}.png'), np.float64) for b in ('R', 'G', 'B', 'NIR', 'RE')])
    if arr.max() > 1.5:
      arr = arr / 255.0 if arr.max() <= 255 else arr / 65535.0
    s += arr.sum((1, 2))
    s2 += (arr ** 2).sum((1, 2))
    n += arr.shape[1] * arr.shape[2]
    lab = np.asarray(Image.open(Path(root) / name[:10] / 'semantics' / f'{name}.png'))
    lab = np.where(lab > 1, 2, lab)
    cls += np.bincount(lab.ravel(), minlength=3)[:3]
  mean = s / n
  std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
  return mean.tolist(), std.tolist(), cls.tolist()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out_dir', required=True)
  ap.add_argument('--dataset_path', default='')
  ap.add_argument('--groups_csv', default='')
  ap.add_argument('--val_frac', type=float, default=0.2)
  ap.add_argument('--split_seed', type=int, default=2023)
  a = ap.parse_args()

  ids = [l.strip() for l in (SPLITS / 'scenes_list.txt').read_text().splitlines() if l.strip()]
  if len(ids) != len(set(ids)):
    raise SystemExit('duplicate IDs in scenes_list.txt')
  legacy = {s: [l.strip() for l in (SPLITS / f'{s}.txt').read_text().splitlines() if l.strip()]
            for s in ('train', 'val', 'test')}
  if set(sum(legacy.values(), [])) != set(ids):
    raise SystemExit('legacy train/val/test do not cover scenes_list.txt exactly')
  by_date = defaultdict(list)
  for i in ids:
    by_date[i[:10]].append(i)
  counts = {d: len(v) for d, v in by_date.items()}
  if counts != EXPECTED_TEST:
    raise SystemExit(f'date counts {counts} != plan {EXPECTED_TEST}; fix the plan or the list before running')
  groups, group_source = read_groups(a.groups_csv, ids)

  out = Path(a.out_dir)
  for test_date in sorted(by_date):
    fold = f'lodo_{test_date}'
    fdir = out / fold
    if fdir.exists():
      raise SystemExit(f'refusing to overwrite {fdir}')
    train, val = [], []
    for d in sorted(by_date):
      if d == test_date:
        continue
      gs = sorted({groups[i] for i in by_date[d]})
      rng = random.Random(f'{a.split_seed}-{d}')
      rng.shuffle(gs)
      n_val = max(1, round(a.val_frac * len(gs)))
      vg = set(gs[:n_val])
      val += [i for i in by_date[d] if groups[i] in vg]
      train += [i for i in by_date[d] if groups[i] not in vg]
    test = list(by_date[test_date])
    sets = {'train': set(train), 'val': set(val), 'test': set(test)}
    assert not (sets['train'] & sets['val'] or sets['train'] & sets['test'] or sets['val'] & sets['test'])
    assert sets['train'] | sets['val'] | sets['test'] == set(ids)
    assert not ({groups[i] for i in train} & {groups[i] for i in val}), 'group leakage train/val'
    fdir.mkdir(parents=True)
    for name, lst in (('train', train), ('val', val), ('test', test)):
      (fdir / f'{name}.txt').write_text('\n'.join(sorted(lst)) + '\n')
    manifest = {'fold_id': fold, 'test_date': test_date, 'group_source': group_source,
                'val_frac': a.val_frac, 'split_seed': a.split_seed,
                'sizes': {k: len(v) for k, v in sets.items()},
                'dates_in_train': sorted({i[:10] for i in train}), 'dates_in_val': sorted({i[:10] for i in val}),
                'sha256': {k: sha(fdir / f'{k}.txt') for k in sets}}
    if a.dataset_path:
      mean, std, cls = band_stats_and_counts(a.dataset_path, sorted(train))
      (fdir / 'norm_stats.json').write_text(json.dumps({'mean': mean, 'std': std, 'source': 'train list only'}, indent=2))
      manifest['train_class_pixels'] = {'bg': cls[0], 'crop': cls[1], 'weed': cls[2]}
      manifest['norm_stats_sha256'] = sha(fdir / 'norm_stats.json')
    (fdir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(fold, manifest['sizes'], group_source)


if __name__ == '__main__':
  main()
