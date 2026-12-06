"""Low-level-refine (LLR) input branches for the Q2 band/branch ablations (E1, E2).

Band order everywhere is [R, G, B, NIR, RE]. Every branch maps the (N,5,H,W) input to
(N,out_channels,H/stride,W/stride) so it can replace `SegFormer5Band.low_level`.

Source keys (llr_source in SegFormer5Band):
  raw_rgb_nir / raw_rgb_re   raw branch (same Conv 5->48, same #params as raw) whose other band(s)
                             are zeroed at the BRANCH input only; the encoder still sees 5 bands.
                             RGB+RE is identical to "MSI minus NIR" and RGB+NIR to "MSI minus RE",
                             so no separate drop-one arms are needed.
  raw_ndvi / raw_ndre / raw_ndvi_ndre   raw 5 bands + index channel(s), conv (5+k)->48.
  raw_pad_nir / raw_pad_re / raw_pad_both   capacity control: same in-channels (5+k) but the extra
                             channels are plain raw-band copies (NIR / RE / NIR+RE), no ratio.
  raw_light                  depthwise-separable 3x3 (stride s) + pointwise, from the same 5 bands.
"""
import torch
import torch.nn as nn

# bands kept at the branch input (0=R, 1=G, 2=B, 3=NIR, 4=RE)
BAND_MASK_SOURCES = {
    'raw_rgb': (0, 1, 2),
    'raw_rgb_nir': (0, 1, 2, 3),
    'raw_rgb_re': (0, 1, 2, 4),
}
INDEX_SOURCES = {'raw_ndvi': ('ndvi',), 'raw_ndre': ('ndre',), 'raw_ndvi_ndre': ('ndvi', 'ndre')}
PAD_SOURCES = {'raw_pad_nir': (3,), 'raw_pad_re': (4,), 'raw_pad_both': (3, 4)}
SPECTRAL_SOURCES = tuple(INDEX_SOURCES) + tuple(PAD_SOURCES) + ('raw_light',)
EXTRA_MASK_SOURCES = ('raw_rgb_nir', 'raw_rgb_re')  # raw_rgb keeps its original code path
ALL_NEW_SOURCES = EXTRA_MASK_SOURCES + SPECTRAL_SOURCES


def band_mask(source, device=None, dtype=torch.float32):
  keep = BAND_MASK_SOURCES[source]
  m = torch.zeros(1, 5, 1, 1, device=device, dtype=dtype)
  m[:, list(keep)] = 1
  return m


def normalized_difference(a, b, eps=1e-6, min_sum=1e-3):
  """(a-b)/(a+b+eps); 0 where a+b <= min_sum (invalid / dark pixels); clamped to [-1, 1].
  Only a reflectance index when inputs are calibrated reflectance on the same scale."""
  s = a + b
  out = (a - b) / (s + eps)
  out = torch.where(s > min_sum, out, torch.zeros_like(out))
  return out.clamp(-1.0, 1.0)


class SpectralLowLevel(nn.Module):
  """Branch for INDEX_SOURCES / PAD_SOURCES / raw_light.

  denorm=(mean, std): per-band stats when the dataset z-scores its input; indices are then
  computed from x*std+mean, i.e. BEFORE z-score (index maths must use same-scale bands)."""

  def __init__(self, kind, out_channels=48, stride=2, denorm=None):
    super().__init__()
    if kind not in SPECTRAL_SOURCES:
      raise ValueError(f'kind must be one of {SPECTRAL_SOURCES}')
    self.kind = kind
    self.stride = stride
    if denorm is not None:
      mean, std = denorm
      self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).view(1, 5, 1, 1))
      self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32).view(1, 5, 1, 1))
    else:
      self.mean = self.std = None
    if kind == 'raw_light':
      self.proj = nn.Sequential(
          nn.Conv2d(5, 5, 3, stride=stride, padding=1, groups=5, bias=False),
          nn.Conv2d(5, out_channels, 1, bias=False),
          nn.BatchNorm2d(out_channels),
          nn.ReLU(inplace=True))
    else:
      extra = len(INDEX_SOURCES.get(kind, ())) or len(PAD_SOURCES[kind])
      self.proj = nn.Sequential(
          nn.Conv2d(5 + extra, out_channels, 3, stride=stride, padding=1, bias=False),
          nn.BatchNorm2d(out_channels),
          nn.ReLU(inplace=True))

  def _extra(self, x):
    if self.kind in PAD_SOURCES:
      return [x[:, i:i + 1] for i in PAD_SOURCES[self.kind]]
    raw = x if self.mean is None else x * self.std + self.mean
    r, nir, re = raw[:, 0:1], raw[:, 3:4], raw[:, 4:5]
    out = []
    for name in INDEX_SOURCES[self.kind]:
      out.append(normalized_difference(nir, r) if name == 'ndvi' else normalized_difference(nir, re))
    return out

  def forward(self, x):
    if self.kind == 'raw_light':
      return self.proj(x)
    return self.proj(torch.cat([x] + self._extra(x), dim=1))
