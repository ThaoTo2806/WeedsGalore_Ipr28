"""E3 baselines for the Q2 plan (U-Net, UPerNet-ResNet50, VM-UNet [Mamba], FarSeg [remote sensing]).

Every baseline is LOCKED in configs/lodo_q2.json under "baselines" and build_baseline() refuses to
build it unless the lock is complete and matches the running environment (_check_lock):
  * name / source / version / license / weights are filled and contain no placeholder
    (<PIN_VERSION>, <COMMIT>, TODO, RECORD_AT_RUN_TIME, ...) anywhere in the entry;
  * every distribution in "requires" is installed at exactly the pinned version;
  * every repository source file in "code_sha256" (own or vendored code) has the recorded SHA-256
    (CRLF normalised to LF);
  * pretrained entries carry a 64-hex "weights_sha256"; the file is hashed before torch.load.
All baselines take `in_channels` bands and return [B, num_classes, H, W] logits at input size.
Models whose decoder needs H, W divisible by 32 are padded (zeros, bottom/right; 600 -> 608) and
their logits cropped back to H x W; a decoder output of any other size is an error, never resized.
"""
import json
import re
from importlib import metadata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .pretrained_io import SHA256_RE, expand_first_conv_weight, load_verified_state_dict, sha256_file, sha256_source

LOCK_FIELDS = ('name', 'source', 'version', 'license', 'weights')
FROM_SCRATCH = 'from scratch'
REPO_ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER_RE = re.compile(r'<[^<>]*>|\b(TODO|TBD|FIXME|XXX|PIN_VERSION|RECORD_AT_RUN_TIME)\b')


class _PadCrop(nn.Module):
  """Zero-pad bottom/right to a multiple of `multiple`, run the model, crop logits to H x W."""

  def __init__(self, model, multiple=32):
    super().__init__()
    self.model = model
    self.multiple = multiple

  def forward(self, x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % self.multiple, (-w) % self.multiple
    xp = F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x
    out = self.model(xp)
    if out.shape[-2:] != xp.shape[-2:]:
      raise RuntimeError(f'{type(self.model).__name__} returned {tuple(out.shape[-2:])} logits for a '
                         f'{tuple(xp.shape[-2:])} input; refusing to resize silently')
    return out[..., :h, :w]


def find_placeholders(obj, path=''):
  """[(json_path, value)] of every string in `obj` that is empty or looks like a placeholder."""
  hits = []
  if isinstance(obj, dict):
    for k, v in obj.items():
      hits += find_placeholders(v, f'{path}.{k}' if path else k)
  elif isinstance(obj, list):
    for i, v in enumerate(obj):
      hits += find_placeholders(v, f'{path}[{i}]')
  elif isinstance(obj, str) and (not obj.strip() or PLACEHOLDER_RE.search(obj)):
    hits.append((path, obj))
  return hits


def installed_version(dist):
  try:
    return metadata.version(dist)
  except metadata.PackageNotFoundError:
    return None


def _public(version):
  return version.split('+', 1)[0]  # drop the local label of CUDA wheels (2.3.2.post1+cu13torch...)


def lock_errors(kind, entry):
  if not entry:
    return [f'no "baselines.{kind}" entry']
  errs = [f'missing field {k!r}' for k in LOCK_FIELDS if not entry.get(k)]
  errs += [f'placeholder/empty value at {p}: {v!r}' for p, v in find_placeholders(entry)]
  requires = entry.get('requires', {})
  if entry.get('package') and requires.get(entry['package']) != entry.get('version'):
    errs.append(f'version {entry.get("version")!r} != requires[{entry["package"]!r}]')
  for dist, pinned in requires.items():
    got = installed_version(dist)
    if got is None:
      errs.append(f'{dist}=={pinned} is not installed')
    elif _public(got) != pinned:
      errs.append(f'{dist} installed {got}, lock pins {pinned}')
  for rel, sha in entry.get('code_sha256', {}).items():
    p = REPO_ROOT / rel
    if not p.is_file():
      errs.append(f'code file {rel} missing')
    elif sha256_source(p) != sha:
      errs.append(f'code file {rel} changed since it was locked (sha256 {sha256_source(p)} != {sha})')
  if entry.get('weights') != FROM_SCRATCH:
    if not SHA256_RE.match(str(entry.get('weights_sha256', ''))):
      errs.append('pretrained entry needs a 64-hex "weights_sha256"')
    if not entry.get('weights_arg'):
      errs.append('pretrained entry needs "weights_arg" (train.py flag holding the weights path)')
    if not entry.get('pretrain_data'):
      errs.append('pretrained entry needs "pretrain_data" (overlap check with the test dates)')
  return errs


def _check_lock(kind, lock_path):
  if not lock_path:
    raise ValueError(f'baseline {kind!r}: pass the locked config via set_lock_path() / --baseline_lock')
  cfg = json.loads(Path(lock_path).read_text())
  entry = cfg.get('baselines', {}).get(kind)
  errs = lock_errors(kind, entry)
  if errs:
    raise ValueError(f'baseline {kind!r} is not locked in {lock_path}:\n  ' + '\n  '.join(errs))
  return entry


_LOCK_PATH = None


def set_lock_path(path):
  global _LOCK_PATH
  _LOCK_PATH = path


def lock_entry(kind):
  return _check_lock(kind, _LOCK_PATH)


def lock_record(kind):
  """What train.py writes into run_config.json (the evaluator compares it with the packaged config)."""
  return {'kind': kind, 'path': str(_LOCK_PATH), 'sha256': sha256_file(_LOCK_PATH), 'entry': lock_entry(kind)}


def _load(entry, weights_path):
  if not weights_path:
    raise ValueError(f'{entry["name"]}: pretrained=True needs --{entry["weights_arg"]}')
  return load_verified_state_dict(weights_path, expected_sha256=entry['weights_sha256'],
                                  key=entry.get('weights_key'))


def _unet(entry, in_channels, num_classes, pretrained, weights_path):
  from .unet import UNet
  if entry['weights'] != FROM_SCRATCH:
    raise ValueError('the locked U-Net is trained from scratch')
  net = UNet(in_channels=in_channels, num_classes=num_classes, **entry.get('model_kwargs', {}))
  net.e3_report = {'weights': FROM_SCRATCH, 'pretrained_flag_ignored': bool(pretrained)}
  return net


def _upernet(entry, in_channels, num_classes, pretrained, weights_path):
  import segmentation_models_pytorch as smp
  # Built 3-band without smp downloads; the ImageNet ResNet50 file is loaded from a hash-checked
  # local path, then smp's own set_in_channels (patch_first_conv) adapts conv1 to `in_channels`.
  model = smp.UPerNet(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=num_classes,
                      **entry.get('model_kwargs', {}))
  report = {'weights': FROM_SCRATCH}
  if pretrained:
    state, record = _load(entry, weights_path)
    rgb_conv1 = state['conv1.weight'].clone()
    model.encoder.load_state_dict(state)
    model.encoder.set_in_channels(in_channels, pretrained=True)
    with torch.no_grad():
      model.encoder.conv1.weight.copy_(expand_first_conv_weight(rgb_conv1, in_channels))
    if not torch.equal(model.encoder.conv1.weight.detach(), expand_first_conv_weight(rgb_conv1, in_channels)):
      raise RuntimeError(f'smp {smp.__version__} conv1 init differs from E15 RGB + mean')
    report = {'weights': entry['weights'], **record,
              'conv1_rule': 'E15: preserve RGB; NIR and RE = RGB mean'}
  else:
    model.encoder.set_in_channels(in_channels, pretrained=False)
  net = _PadCrop(model, multiple=32)
  net.e3_report = report
  return net


def _mamba(entry, in_channels, num_classes, pretrained, weights_path):
  from .third_party.vmunet import VMUNet5Band
  net = VMUNet5Band(in_channels=in_channels, num_classes=num_classes, **entry.get('model_kwargs', {}))
  report = {'weights': FROM_SCRATCH}
  if pretrained:
    state, record = _load(entry, weights_path)
    report = {'weights': entry['weights'], **record, **net.load_pretrained(state)}
  net.e3_report = report
  return net


def _remote(entry, in_channels, num_classes, pretrained, weights_path):
  from .third_party.farseg import FarSeg5Band
  net = FarSeg5Band(in_channels=in_channels, num_classes=num_classes, **entry.get('model_kwargs', {}))
  report = {'weights': FROM_SCRATCH}
  if pretrained:
    state, record = _load(entry, weights_path)
    report = {'weights': entry['weights'], **record, **net.load_pretrained_backbone(state)}
  net.e3_report = report
  return net


BUILDERS = {'unet': _unet, 'upernet': _upernet, 'mamba': _mamba, 'remote': _remote}


def build_baseline(kind, in_channels=5, num_classes=3, pretrained=True, weights_path=None):
  """pretrained=False builds the identical architecture without loading weights (evaluator: the
  trained best_val.pth is then loaded with strict=True)."""
  if kind not in BUILDERS:
    raise ValueError(f'unknown baseline {kind!r}; choose from {sorted(BUILDERS)}')
  entry = _check_lock(kind, _LOCK_PATH)
  return BUILDERS[kind](entry, in_channels, num_classes, pretrained, weights_path)
