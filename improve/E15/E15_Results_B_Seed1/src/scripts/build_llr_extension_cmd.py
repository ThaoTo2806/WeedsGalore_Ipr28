"""Build the training command for an LLR-extension arm from the frozen Raw LLR seed0 run_config.json.

All flags come from the base run_config (never from train.py defaults); only the config's
`overrides` change, plus the per-run runtime flags. Verifies `must_equal_base`, prints the flag diff
and the command (does NOT run anything).

  python src/scripts/build_llr_extension_cmd.py --config configs/llr_extension_raw_rgb.json \
      --base_run_config <evidence>/B2_RAW/seed0/run_config.json --seed 0 --out_dir <dir> \
      --dataset_path <root> [--ckpt_resnet ckpts/resnet50-19c8e357.pth]
"""
import argparse, hashlib, json, re, shlex, sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--config', required=True)
  ap.add_argument('--base_run_config', required=True)
  ap.add_argument('--seed', type=int, required=True)
  ap.add_argument('--out_dir', required=True)
  ap.add_argument('--dataset_path', required=True)
  ap.add_argument('--ckpt_resnet', default='')
  ap.add_argument('--evidence_out', default='', help='JSON file to record dropped flags and ResNet SHA256 (not overwritten)')
  a = ap.parse_args()
  cfg = json.loads(Path(a.config).read_text())
  base = json.loads(Path(a.base_run_config).read_text())['flags']
  defined = set(re.findall(r"flags\.DEFINE_\w+\(\s*'(\w+)'", (SRC / 'train.py').read_text()))
  dropped = sorted(k for k in base if k not in defined)
  critical = set(cfg.get('must_equal_base', []))
  if set(dropped) & critical:
    sys.exit(f'FAIL critical base flags not defined in train.py: {sorted(set(dropped) & critical)}')
  print('# base flags not defined in train.py (dropped):', dropped)
  flags = {k: v for k, v in base.items() if k in defined}
  flags.update(cfg['overrides'])
  runtime = {'seed': a.seed, 'out_dir': a.out_dir, 'dataset_path': a.dataset_path,
             'run_name': f"{cfg['arm']}__seed{a.seed}", 'arm_id': base.get('arm_id', '')}
  resnet_sha = None
  if a.ckpt_resnet:
    runtime['ckpt_resnet'] = a.ckpt_resnet
    resnet_sha = hashlib.sha256(Path(a.ckpt_resnet).read_bytes()).hexdigest()
    print('ckpt_resnet sha256:', resnet_sha)
  elif 'ckpt_resnet' in cfg.get('runtime_flags_set_by_cell', []):
    sys.exit('FAIL --ckpt_resnet is required for this config (SHA256 provenance)')
  if a.evidence_out:
    ev = Path(a.evidence_out)
    if ev.exists():
      sys.exit(f'refusing to overwrite {ev}')
    ev.parent.mkdir(parents=True, exist_ok=True)
    ev.write_text(json.dumps({'config': a.config, 'base_run_config': a.base_run_config,
                              'dropped_base_flags': dropped, 'ckpt_resnet': a.ckpt_resnet,
                              'ckpt_resnet_sha256': resnet_sha}, indent=2))
  flags.update(runtime)
  bad = [k for k in cfg['must_equal_base'] if k in defined and flags.get(k) != base.get(k)]
  unknown = [k for k in cfg['overrides'] if k not in defined]
  if bad or unknown:
    sys.exit(f'FAIL must_equal_base violated: {bad}; overrides not defined in train.py: {unknown}')
  print('# flags differing from base:', {k: (base.get(k), v) for k, v in flags.items()
                                         if base.get(k) != v and k not in runtime})
  parts = ['python', 'src/train.py'] + [f'--{k}={",".join(map(str, v)) if isinstance(v, list) else v}'
                                       for k, v in sorted(flags.items()) if v is not None]
  print(' '.join(shlex.quote(p) for p in parts))


if __name__ == '__main__':
  main()
