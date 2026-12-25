"""LODO experiment runner for the Q2 plan. Prints (default) or executes training commands.

  # on Kaggle, pass the key of the experiment you are about to run:
  python src/scripts/run_lodo.py --config configs/lodo_q2.json --exp E1 \
      --base_run_config <evidence>/B2_RAW/seed0/run_config.json --dataset_path <root> \
      [--arms raw_msi,f1] [--folds lodo_2023-05-25] [--seeds 0,1] [--execute]

The experiment key selects the function:
  E0-E4 -> run_train_grid   (fold x arm x seed; runs shared between experiments are reused)
  E5/E7/E8 -> run_script    (prints the configured script; pass its own args after --)
  E6 -> manual / not implemented
All flags come from the frozen base run_config (never from train.py defaults); only the arm overrides,
the LODO flags (split_dir, fold_id, norm_stats, best_ckpt_source) and per-run flags change.
Runs already finished with an identical config hash are skipped; a hash mismatch aborts (no silent resume).
Nothing is overwritten; partial runs are reported and blocked.
"""
import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
NON_FLAG_KEYS = {'needs_ckpt_resnet', 'needs_baseline_weights'}
SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def defined_flags():
  return set(re.findall(r"flags\.DEFINE_\w+\(\s*'(\w+)'", (SRC / 'train.py').read_text()))


def config_hash(flags):
  keep = {k: v for k, v in flags.items() if k not in ('seed', 'out_dir', 'run_name', 'dataset_path')}
  # hash split/norm CONTENT too, so editing a manifest at the same path invalidates reuse
  content = {}
  for key in ('split_dir', 'norm_stats'):
    p = flags.get(key)
    if p:
      p = Path(p)
      files = [p / n for n in ('train.txt', 'val.txt', 'test.txt')] if p.is_dir() else [p]
      content[key] = [hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else 'MISSING' for f in files]
  keep['_content'] = content
  return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build_flags(cfg, base, arm, fold, seed, a, defined):
  arm_cfg = {k: v for k, v in cfg['arms'][arm].items() if k not in NON_FLAG_KEYS}
  missing = [k for k in cfg['inherit_from_base'] if k not in base]
  if missing:
    raise SystemExit(f'base run_config lacks protocol flags: {missing}')
  flags = {k: base[k] for k in cfg['inherit_from_base']}
  flags.update(cfg.get('lodo_overrides', {}))
  flags.update(arm_cfg)
  split_dir = str(Path(a.splits_root or cfg['splits_root']) / fold)
  flags.update({'split_dir': split_dir, 'fold_id': fold, 'seed': seed,
                'dataset_path': a.dataset_path or cfg['dataset_path'],
                'baseline_lock': a.config})
  if flags.get('input_norm') == 'zscore':
    flags['norm_stats'] = str(Path(split_dir) / 'norm_stats.json')
  if cfg['arms'][arm].get('needs_ckpt_resnet'):
    if not a.ckpt_resnet:
      raise SystemExit(f'{arm}: --ckpt_resnet required (SHA256 provenance)')
    sha = str(cfg.get('ckpt_resnet', {}).get('sha256', ''))
    if not SHA256_RE.match(sha):
      raise SystemExit(f'{arm}: config "ckpt_resnet.sha256" must be the full 64-hex SHA-256, got {sha!r}')
    flags['ckpt_resnet'] = a.ckpt_resnet
    flags['ckpt_resnet_sha256'] = sha
  if cfg['arms'][arm].get('needs_baseline_weights'):
    if not a.baseline_weights:
      raise SystemExit(f'{arm}: --baseline_weights required (pretrained file locked in "baselines")')
    flags['baseline_weights'] = a.baseline_weights
  unknown = [k for k in flags if k not in defined]
  if unknown:
    raise SystemExit(f'flags not defined in train.py: {unknown}')
  flags['run_name'] = f'{arm}__{fold}__seed{seed}'
  runs_root = Path(a.runs_root or cfg['runs_root'])
  flags['out_dir'] = str(runs_root / arm / fold / f'seed{seed}')
  return flags


def command(flags):
  parts = ['python', 'src/train.py'] + [
      f'--{k}={",".join(map(str, v)) if isinstance(v, list) else v}' for k, v in sorted(flags.items()) if v is not None]
  return ' '.join(shlex.quote(p) for p in parts)


def run_train_grid(exp, cfg, a):
  spec = cfg['experiments'][exp]
  base = json.loads(Path(a.base_run_config).read_text())['flags']
  defined = defined_flags()
  arms = a.arms.split(',') if a.arms else spec['arms']
  folds = a.folds.split(',') if a.folds else spec.get('folds', cfg['folds'])
  seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else spec.get('seeds', cfg['seeds'])
  bad = [x for x in arms if x not in spec['arms']]
  if bad:
    raise SystemExit(f'arms {bad} are not part of {exp}: {spec["arms"]}')
  todo, done, blocked = [], [], []
  for arm in arms:
    for fold in folds:
      for seed in seeds:
        flags = build_flags(cfg, base, arm, fold, seed, a, defined)
        pilot = spec.get('pilot')
        if pilot:  # pilot runs live in their own dir so E1 never reuses a shortened run
          flags['epochs'] = pilot['epochs']
          flags['out_dir'] = str(Path(a.runs_root or cfg['runs_root']) / pilot['runs_subdir'] / arm / fold / f'seed{seed}')
        out = Path(flags['out_dir'])
        h = config_hash(flags)
        stored = out / 'lodo_config_hash.txt'
        if (out / 'run_summary.json').exists():
          if not stored.exists():
            blocked.append(f'{out} (finished but lodo_config_hash.txt missing: cannot verify, not reused)')
            continue
          if stored.read_text().strip() != h:
            raise SystemExit(f'{out}: finished run has a different config hash; refusing to reuse or overwrite')
          ckpt = out / 'best_val.pth'
          summ = json.loads((out / 'run_summary.json').read_text())
          if not ckpt.exists() or summ.get('best_val_sha256') != hashlib.sha256(ckpt.read_bytes()).hexdigest():
            blocked.append(f'{out} (best_val.pth missing or SHA256 != run_summary: not reused)')
            continue
          done.append(str(out))
        elif out.exists() and any(out.iterdir()):
          blocked.append(f'{out} (partial run: inspect and move aside manually)')
        else:
          todo.append((flags, h))
  print(f'# {exp}: {len(todo)} to run, {len(done)} already done (reused), {len(blocked)} blocked partial runs')
  for flags, h in todo:
    cmd = command(flags)
    print(cmd)
    if a.execute:
      out = Path(flags['out_dir'])
      out.mkdir(parents=True, exist_ok=True)
      (out / 'lodo_config_hash.txt').write_text(h)
      subprocess.run(shlex.split(cmd), check=True, cwd=ROOT)
  for b in blocked:
    print('# BLOCKED', b)


def run_script(exp, cfg, a):
  spec = cfg['experiments'][exp]
  cmd = ['python', spec['script']] + list(a.extra)
  print(f'# {exp}: {spec["purpose"]}')
  print(' '.join(shlex.quote(c) for c in cmd))
  if a.execute:
    subprocess.run(cmd, check=True, cwd=ROOT)


def run_manual(exp, cfg, a):
  raise SystemExit(f'{exp}: {cfg["experiments"][exp]["purpose"]}')


DISPATCH = {'train': run_train_grid, 'script': run_script, 'manual': run_manual}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--config', default='configs/lodo_q2.json')
  ap.add_argument('--exp', required=True, help='E0..E8')
  ap.add_argument('--base_run_config', default='')
  ap.add_argument('--dataset_path', default='')
  ap.add_argument('--splits_root', default='')
  ap.add_argument('--runs_root', default='')
  ap.add_argument('--ckpt_resnet', default='')
  ap.add_argument('--baseline_weights', default='', help='E3 mamba: VMamba-S checkpoint locked in "baselines.mamba"')
  ap.add_argument('--arms', default='')
  ap.add_argument('--folds', default='')
  ap.add_argument('--seeds', default='')
  ap.add_argument('--execute', action='store_true', help='run the commands (default: only print)')
  ap.add_argument('extra', nargs=argparse.REMAINDER, help='after --: arguments for script experiments')
  a = ap.parse_args()
  cfg = json.loads(Path(a.config).read_text())
  if a.exp not in cfg['experiments']:
    sys.exit(f'unknown experiment {a.exp}; choose from {sorted(cfg["experiments"])}')
  kind = cfg['experiments'][a.exp]['kind']
  if kind == 'train' and not a.base_run_config:
    sys.exit('--base_run_config (Raw LLR seed0 run_config.json) is required for training experiments')
  a.extra = [x for x in a.extra if x != '--']
  DISPATCH[kind](a.exp, cfg, a)


if __name__ == '__main__':
  main()
