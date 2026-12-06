"""Static LODO protocol checks (no torch needed). Run after build_lodo_splits.py:
  LODO_SPLITS=<splits_lodo dir> pytest tests/test_lodo_protocol.py
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'scripts'))
CFG = json.loads((ROOT / 'configs' / 'lodo_q2.json').read_text())
SPLITS = os.environ.get('LODO_SPLITS')
EXPECTED = {'2023-05-25': 48, '2023-05-30': 48, '2023-06-06': 48, '2023-06-15': 12}


def _ids(p):
  return [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]


def test_config_has_all_experiments():
  assert {f'E{i}' for i in range(9)} <= set(CFG['experiments'])


def test_every_experiment_arm_is_defined():
  for key, exp in CFG['experiments'].items():
    for arm in exp.get('arms', []):
      assert arm in CFG['arms'], (key, arm)


def test_arm_overrides_do_not_touch_protocol_flags():
  protected = {'seed', 'fold_id', 'split_dir', 'norm_stats', 'dataset_size_train', 'ignore_index'}
  for arm, flags in CFG['arms'].items():
    assert not protected & set(flags), (arm, protected & set(flags))


@pytest.mark.skipif(not SPLITS, reason='set LODO_SPLITS to the build_lodo_splits.py output dir')
def test_folds_are_disjoint_and_sized():
  folds = sorted(p for p in Path(SPLITS).iterdir() if p.is_dir())
  assert len(folds) == 4
  for f in folds:
    tr, va, te = (_ids(f / f'{n}.txt') for n in ('train', 'val', 'test'))
    for lst in (tr, va, te):
      assert len(lst) == len(set(lst))
    assert not (set(tr) & set(te) or set(va) & set(te) or set(tr) & set(va))
    dates = {i[:10] for i in te}
    assert len(dates) == 1
    d = dates.pop()
    assert len(te) == EXPECTED[d]
    assert all(i[:10] != d for i in tr + va)
    assert {i[:10] for i in tr + va} == set(EXPECTED) - {d}
