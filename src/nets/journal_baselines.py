"""E3 baselines for the Q2 plan. Not run locally.

Every baseline must be LOCKED (name, source URL, version/commit, license, pretrained weights) in
configs/lodo_q2.json under "baselines" BEFORE it is trained; build_baseline() refuses an unlocked entry.
All baselines take 5-band input and return logits at input resolution.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LOCK_FIELDS = ('name', 'source', 'version', 'license', 'weights')


class _ResizeLogits(nn.Module):
  """Wrap a model so the output is bilinearly resized to the input size."""

  def __init__(self, model, takes_dict=False):
    super().__init__()
    self.model = model
    self.takes_dict = takes_dict

  def forward(self, x):
    out = self.model(x)
    if hasattr(out, 'logits'):
      out = out.logits
    if out.shape[-2:] != x.shape[-2:]:
      out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
    return out


def _check_lock(kind, lock_path):
  if not lock_path:
    raise ValueError(f'baseline {kind!r}: pass the locked config via set_lock_path() / BASELINE_LOCK')
  cfg = json.loads(Path(lock_path).read_text())
  entry = cfg.get('baselines', {}).get(kind)
  missing = [k for k in LOCK_FIELDS if not entry or not entry.get(k)]
  if missing:
    raise ValueError(f'baseline {kind!r} is not locked in {lock_path}: missing {missing}. '
                     'Fill name/source/version/license/weights before training (plan E3).')
  return entry


_LOCK_PATH = None


def set_lock_path(path):
  global _LOCK_PATH
  _LOCK_PATH = path


def _unet(in_channels, num_classes, pretrained):
  from nets import UNet
  return UNet(in_channels=in_channels, num_classes=num_classes)


def _upernet(in_channels, num_classes, pretrained):
  import segmentation_models_pytorch as smp  # version pinned in the lock entry
  return _ResizeLogits(smp.UPerNet(encoder_name='resnet50',
                                   encoder_weights='imagenet' if pretrained else None,
                                   in_channels=in_channels, classes=num_classes))


def _external(kind):
  def build(in_channels, num_classes, pretrained):
    entry = _check_lock(kind, _LOCK_PATH)
    # Mamba / recent remote-sensing model: import the locked package named in the lock entry.
    # Implement the adapter after the model is chosen and its license verified; the adapter must
    # (1) accept `in_channels` bands, (2) return [B, num_classes, H, W] logits, (3) not use
    # test-date data for pretraining.
    raise NotImplementedError(f'{kind}: adapter for locked model {entry["name"]} not written yet')
  return build


BUILDERS = {'unet': _unet, 'upernet': _upernet, 'mamba': _external('mamba'), 'remote': _external('remote')}


def build_baseline(kind, in_channels=5, num_classes=3, pretrained=True):
  if kind not in BUILDERS:
    raise ValueError(f'unknown baseline {kind!r}; choose from {sorted(BUILDERS)}')
  if kind in ('upernet',):
    _check_lock(kind, _LOCK_PATH)
  return BUILDERS[kind](in_channels, num_classes, pretrained)
