"""Verified loading of pretrained weights (E3 baselines + DeepLabV3+ ResNet50).

Every pretrained file is hashed (SHA-256) BEFORE torch.load; the hash is compared with the value
recorded in configs/lodo_q2.json and returned so train.py can write it into run_config.json.
Only depends on torch (no absl), so the evaluator can import it without parsing train flags.
"""
import hashlib
import re
from pathlib import Path

import torch

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
# torchvision legacy files are named <arch>-<first 8 hex of SHA-256>.pth (torch.hub check_hash convention)
TORCHVISION_NAME_RE = re.compile(r'-([0-9a-f]{8,})\.pth$')


def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      digest.update(chunk)
  return digest.hexdigest()


def sha256_source(path):
  """SHA-256 of a text source file with CRLF normalised to LF (same value on Windows and Kaggle)."""
  return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify_file(path, expected_sha256=None, url_name=None):
  """Hash `path` and check it. Returns the full SHA-256.

  expected_sha256: full 64-hex digest (preferred). url_name: official file name such as
  'resnet50-19c8e357.pth'; when no full digest is given the file hash must start with its hash prefix.
  """
  path = Path(path)
  if not path.is_file():
    raise FileNotFoundError(f'pretrained weights not found: {path} (no silent download)')
  sha = sha256_file(path)
  if expected_sha256:
    expected_sha256 = expected_sha256.lower()
    if not SHA256_RE.match(expected_sha256):
      raise ValueError(f'expected SHA-256 for {path} is not a 64-hex digest: {expected_sha256!r}')
    if sha != expected_sha256:
      raise ValueError(f'SHA-256 mismatch for {path}: got {sha}, expected {expected_sha256}')
  elif url_name:
    m = TORCHVISION_NAME_RE.search(url_name)
    if not m or not sha.startswith(m.group(1)):
      raise ValueError(f'SHA-256 of {path} ({sha}) does not match the hash prefix of {url_name}')
  else:
    raise ValueError(f'no expected hash for {path}: refusing to load unverified weights')
  return sha


def load_verified_state_dict(path, expected_sha256=None, url_name=None, key=None):
  """verify_file() then torch.load (weights_only). Returns (state_dict, record)."""
  sha = verify_file(path, expected_sha256, url_name)
  # E3 pinned legacy ResNet50 TAR
  try:
      obj = torch.load(path, map_location='cpu', weights_only=True)
  except RuntimeError as exc:
      import hashlib
      import tempfile
      from pathlib import Path

      pinned = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
      if expected_sha256 != pinned or "legacy .tar format" not in str(exc):
          raise
      payload = Path(path).read_bytes()
      if hashlib.sha256(payload).hexdigest() != pinned:
          raise ValueError("Legacy ResNet50 checksum mismatch") from exc
      with tempfile.TemporaryFile() as verified:
          verified.write(payload)
          verified.seek(0)
          obj = torch.load(verified, map_location='cpu', weights_only=False)
  if key:
    if key not in obj:
      raise KeyError(f'{path}: key {key!r} not in checkpoint (keys: {sorted(obj)[:10]})')
    obj = obj[key]
  record = {'path': str(path), 'sha256': sha, 'checkpoint_key': key, 'n_tensors': len(obj)}
  return obj, record


def expand_first_conv_weight(weight, in_channels):
  """3 -> N band rule of segmentation_models_pytorch (encoders/_utils.patch_first_conv, v0.5.0):
  channel i takes the pretrained RGB filter i % 3 and the whole kernel is scaled by 3 / N.
  For WeedsGalore band order (R, G, B, NIR, RE): NIR <- R filter, RE <- G filter, all x 0.6."""
  if weight.shape[1] != 3:
    raise ValueError(f'expected a 3-band pretrained kernel, got {tuple(weight.shape)}')
  if in_channels == 3:
    return weight.clone()
  new = torch.empty(weight.shape[0], in_channels, *weight.shape[2:], dtype=weight.dtype)
  for i in range(in_channels):
    new[:, i] = weight[:, i % 3]
  return new * (3.0 / in_channels)
