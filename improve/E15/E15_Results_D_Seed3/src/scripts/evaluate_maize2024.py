"""Guard for the independent (Maize2024 candidate) zero-shot test.

Refuses to run until configs/llr_extension_maize2024_protocol.json has every audit field filled
and tiling frozen. The dataset loader is intentionally NOT implemented: band layout, label
mapping and ignore mask are unknown and must not be guessed.
"""
import json, sys
from pathlib import Path

CFG = Path(__file__).resolve().parents[2] / 'configs' / 'llr_extension_maize2024_protocol.json'


def main():
  cfg = json.loads(CFG.read_text())
  missing = [k for k, v in cfg['audit'].items() if v in (None, '', 'unknown')]
  missing += [f'tiling.{k}' for k, v in cfg['tiling'].items() if v is None]
  must_true = ['dataset_available', 'has_5_bands_R_G_B_NIR_RE', 'bands_co_registered']
  invalid = [k for k in must_true if cfg['audit'].get(k) is not True]
  if cfg['audit'].get('access_history') not in (None, 'never_used_for_development'):
    invalid.append('access_history (must be never_used_for_development)')
  if missing or invalid or cfg.get('status') != 'frozen':
    sys.exit(f'STOP: independent-test audit incomplete or invalid (missing={missing}, invalid={invalid}); '
             f'status={cfg.get("status")}. Fill and freeze the protocol, then implement the loader '
             'for the verified format.')
  sys.exit('Loader not implemented: add a Maize2024 Dataset yielding (img[5,H,W], label, ignore_mask) '
           'and reuse llr_extension_eval.predict/confusion on labeled pixels only.')


if __name__ == '__main__':
  main()
