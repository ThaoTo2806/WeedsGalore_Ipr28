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


def test_locked_code_hashes_match_repository():
  import hashlib
  for kind, entry in CFG['baselines'].items():
    for rel, sha in (entry.get('code_sha256', {}) if isinstance(entry, dict) else {}).items():
      got = hashlib.sha256((ROOT / rel).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
      assert got == sha, (kind, rel, 'update code_sha256 in configs/lodo_q2.json')


def _jb():
  pytest.importorskip('torch')
  sys.path.insert(0, str(ROOT / 'src'))
  from nets import journal_baselines
  return journal_baselines


def test_check_lock_rejects_placeholders_and_wrong_installed_version():
  jb = _jb()
  from importlib import metadata
  base = {'name': 'm', 'source': 's', 'license': 'MIT', 'weights': 'from scratch', 'pretrain_data': 'none'}
  assert any('placeholder' in e for e in jb.lock_errors('x', {**base, 'version': '<PIN_VERSION>'}))
  assert any('placeholder' in e for e in jb.lock_errors('x', {**base, 'version': '1', 'note': 'TODO'}))
  pinned = {**base, 'version': '0.0.1', 'package': 'pytest', 'requires': {'pytest': '0.0.1'}}
  assert any('pytest installed' in e for e in jb.lock_errors('x', pinned))
  ok = {**base, 'version': metadata.version('pytest'), 'package': 'pytest',
        'requires': {'pytest': metadata.version('pytest')}}
  assert jb.lock_errors('x', ok) == []
  assert any('weights_sha256' in e for e in jb.lock_errors('x', {**ok, 'weights': 'imagenet'}))


def test_registry_entries_have_no_placeholders():
  jb = _jb()
  for kind in jb.BUILDERS:
    assert jb.find_placeholders(CFG['baselines'][kind]) == [], kind


def test_evaluator_reads_packaged_config(tmp_path):
  pytest.importorskip('torch')
  try:
    import eval_lodo
  except ImportError as e:
    pytest.skip(f'evaluator deps missing: {e}')
  entry = CFG['baselines']['unet']
  batch = tmp_path / 'E3_part01'
  (batch / 'config').mkdir(parents=True)
  (batch / 'config' / 'lodo_q2.json').write_text(json.dumps({'baselines': {'unet': entry}}))
  run_dir = batch / 'unet' / 'lodo_2023-05-25' / 'seed0'
  run_dir.mkdir(parents=True)
  run = {'flags': {'journal_baseline': 'unet', 'baseline_lock': '/kaggle/working/gone/lodo_q2.json'},
         'journal_baseline': {'lock': {'entry': entry}}}
  path, got = eval_lodo.resolve_baseline_lock(run, run_dir)
  assert path.resolve() == (batch / 'config' / 'lodo_q2.json').resolve() and got == entry
  run['journal_baseline']['lock']['entry'] = {**entry, 'version': 'another'}
  with pytest.raises(SystemExit):
    eval_lodo.resolve_baseline_lock(run, run_dir)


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
