# Copyright (c) TorchGeo Contributors. All rights reserved.
# SPDX-License-Identifier: MIT
# FarSeg: Zheng, Zhong, Wang & Ma, "Foreground-Aware Relation Network for Geospatial Object
# Segmentation in High Spatial Resolution Remote Sensing Imagery", CVPR 2020 (arXiv:2011.09766).
# Vendored from microsoft/torchgeo v0.10.1 (commit e2c69f47e5e934652836b0ba821ea1469e0d6a11),
# torchgeo/models/farseg.py. Changes: the backbone is always a torchvision ResNet built WITHOUT
# weights (pretrained weights are loaded by nets/journal_baselines.py from a SHA-256-checked local
# file and conv1 is expanded to the input bands); torchgeo's own multispectral ResNet weights and the
# torchgeo package dependency are removed; FarSeg5Band pads/crops to a multiple of 32.
import math
from collections import OrderedDict

import torch.nn.functional as F
from torch import Tensor
from torch.nn import (BatchNorm2d, Conv2d, Identity, Module, ModuleList, ReLU, Sequential, Sigmoid,
                      UpsamplingBilinear2d)
from torchvision.models import resnet as torchvision_resnet
from torchvision.ops import FeaturePyramidNetwork as FPN


class FarSeg(Module):
  """Foreground-Aware Relation Network (FarSeg), torchgeo v0.10.1 architecture."""

  def __init__(self, backbone: str = 'resnet50', classes: int = 16) -> None:
    super().__init__()
    if backbone in ['resnet18', 'resnet34']:
      max_channels = 512
    elif backbone in ['resnet50', 'resnet101']:
      max_channels = 2048
    else:
      raise ValueError(f'unknown backbone: {backbone}.')
    self.backbone = getattr(torchvision_resnet, backbone)(weights=None)
    self.fpn = FPN(in_channels_list=[max_channels // (2 ** (3 - i)) for i in range(4)], out_channels=256)
    self.fsr = _FSRelation(max_channels, [256] * 4, 256)
    self.decoder = _LightWeightDecoder(256, 128, classes)

  def forward(self, x: Tensor) -> Tensor:
    x = self.backbone.conv1(x)
    x = self.backbone.bn1(x)
    x = self.backbone.relu(x)
    x = self.backbone.maxpool(x)

    c2 = self.backbone.layer1(x)
    c3 = self.backbone.layer2(c2)
    c4 = self.backbone.layer3(c3)
    c5 = self.backbone.layer4(c4)
    features = [c2, c3, c4, c5]

    scene_embedding = F.adaptive_avg_pool2d(features[-1], 1)
    fpn_features = self.fpn(OrderedDict({f'c{i + 2}': features[i] for i in range(4)}))
    features = [v for k, v in fpn_features.items()]
    features = self.fsr(scene_embedding, features)
    return self.decoder(features)


class _FSRelation(Module):
  """F-S Relation module."""

  def __init__(self, scene_embedding_channels: int, in_channels_list: list, out_channels: int) -> None:
    super().__init__()
    self.scene_encoder = ModuleList([
        Sequential(Conv2d(scene_embedding_channels, out_channels, 1), ReLU(True),
                   Conv2d(out_channels, out_channels, 1))
        for _ in range(len(in_channels_list))])
    self.content_encoders = ModuleList()
    self.feature_reencoders = ModuleList()
    for c in in_channels_list:
      self.content_encoders.append(Sequential(Conv2d(c, out_channels, 1), BatchNorm2d(out_channels), ReLU(True)))
      self.feature_reencoders.append(Sequential(Conv2d(c, out_channels, 1), BatchNorm2d(out_channels), ReLU(True)))
    self.normalizer = Sigmoid()

  def forward(self, scene_feature: Tensor, features: list) -> list:
    content_feats = [c_en(p_feat) for c_en, p_feat in zip(self.content_encoders, features)]
    scene_feats = [op(scene_feature) for op in self.scene_encoder]
    relations = [self.normalizer((sf * cf).sum(dim=1, keepdim=True)) for sf, cf in zip(scene_feats, content_feats)]
    p_feats = [op(p_feat) for op, p_feat in zip(self.feature_reencoders, features)]
    return [r * p for r, p in zip(relations, p_feats)]


class _LightWeightDecoder(Module):
  """Light Weight Decoder."""

  def __init__(self, in_channels: int, out_channels: int, num_classes: int, in_feature_output_strides=None,
               out_feature_output_stride: int = 4) -> None:
    if in_feature_output_strides is None:
      in_feature_output_strides = [4, 8, 16, 32]
    super().__init__()
    self.blocks = ModuleList()
    for in_feat_os in in_feature_output_strides:
      num_upsample = int(math.log2(int(in_feat_os))) - int(math.log2(int(out_feature_output_stride)))
      num_layers = num_upsample if num_upsample != 0 else 1
      self.blocks.append(Sequential(*[
          Sequential(
              Conv2d(in_channels if idx == 0 else out_channels, out_channels, 3, 1, 1, bias=False),
              BatchNorm2d(out_channels),
              ReLU(inplace=True),
              UpsamplingBilinear2d(scale_factor=2) if num_upsample != 0 else Identity())
          for idx in range(num_layers)]))
    self.classifier = Sequential(Conv2d(out_channels, num_classes, 3, 1, 1), UpsamplingBilinear2d(scale_factor=4))

  def forward(self, features: list) -> Tensor:
    inner_feat_list = [block(features[idx]) for idx, block in enumerate(self.blocks)]
    out_feat = sum(inner_feat_list) / len(inner_feat_list)
    return self.classifier(out_feat)


class FarSeg5Band(Module):
  """FarSeg on `in_channels` bands. The light-weight decoder sums 4 pyramid levels upsampled by
  fixed x2 steps, so H and W must be multiples of 32: the input is zero-padded (bottom/right,
  600 -> 608) and the logits are cropped back to H x W."""

  PAD_MULTIPLE = 32

  def __init__(self, in_channels=5, num_classes=3, backbone='resnet50'):
    super().__init__()
    self.farseg = FarSeg(backbone=backbone, classes=num_classes)
    if in_channels != 3:
      old = self.farseg.backbone.conv1
      self.farseg.backbone.conv1 = Conv2d(in_channels, old.out_channels, kernel_size=old.kernel_size,
                                          stride=old.stride, padding=old.padding, bias=False)

  def forward(self, x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % self.PAD_MULTIPLE, (-w) % self.PAD_MULTIPLE
    if ph or pw:
      x = F.pad(x, (0, pw, 0, ph))
    return self.farseg(x)[..., :h, :w]

  def load_pretrained_backbone(self, resnet_state):
    """ImageNet ResNet weights -> backbone; conv1 expanded 3 -> in_channels with the smp rule."""
    from ..pretrained_io import expand_first_conv_weight
    state = dict(resnet_state)
    in_ch = self.farseg.backbone.conv1.in_channels
    state['conv1.weight'] = expand_first_conv_weight(state['conv1.weight'], in_ch)
    self.farseg.backbone.load_state_dict(state, strict=True)
    return {'loaded_tensors': len(state), 'from_scratch': ['fpn.*', 'fsr.*', 'decoder.*'],
            'conv1_rule': 'smp patch_first_conv: band i <- RGB filter i%3, x3/in_channels'}
