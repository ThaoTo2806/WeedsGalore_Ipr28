"""E3 preflight on the Kaggle T4 (run once per session BEFORE run_lodo.py --exp E3).
Runs one synthetic FP16 optimization step per baseline at batch size 8, then checks strict checkpoint reload.

  python src/scripts/e3_baseline_preflight.py --config configs/lodo_q2.json \
      --ckpt_resnet ckpts/resnet50-19c8e357.pth --baseline_weights <vssmsmall_dp03_ckpt_epoch_238.pth> \
      --out /kaggle/working/e3_preflight.json [--batch_size 8] [--only unet,upernet,mamba,remote]

Checks, per baseline locked in configs/lodo_q2.json:
  1. lock: no placeholder, installed versions == pinned (smp 0.5.0, mamba-ssm 2.3.2.post1), code hashes;
  2. pretrained files: SHA-256 == lock (ResNet50 for DeepLabV3+/UPerNet/FarSeg, VMamba-S for VM-UNet);
  3. mamba only: selective_scan_cuda imports on this GPU and matches the PyTorch reference (fwd + grads);
  4. build with pretrained weights, eval forward on 1 x 5 x 600 x 600 -> logits exactly 1 x 3 x 600 x 600
     (pad 600 -> 608 + crop for UPerNet / VM-UNet / FarSeg), finite;
  5. one fp16-autocast train step at the protocol micro-batch (--batch_size, default 8) -> peak memory;
  6. evaluator path: rebuild with pretrained=False and load the state_dict with strict=True.
Exit code 1 if any check fails; the JSON report is written either way.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from nets import journal_baselines as jb  # noqa: E402
from nets.pretrained_io import verify_file  # noqa: E402

KINDS = ('deeplabv3plus', 'unet', 'upernet', 'mamba', 'remote')


def env_info():
  info = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
          'cuda_available': torch.cuda.is_available()}
  if torch.cuda.is_available():
    info['gpu'] = torch.cuda.get_device_name(0)
    info['capability'] = 'sm_%d%d' % torch.cuda.get_device_capability(0)
  for dist in ('segmentation-models-pytorch', 'mamba-ssm', 'torchvision', 'timm'):
    info[dist] = jb.installed_version(dist)
  try:
    info['nvcc'] = subprocess.check_output(['nvcc', '--version'], text=True).strip().splitlines()[-1]
  except Exception:
    info['nvcc'] = None
  return info


def scan_parity(device):
  from nets.third_party.selective_scan import kernel, selective_scan_fn, selective_scan_ref
  kernel()
  torch.manual_seed(0)
  b, k, d, n, l = 2, 4, 8, 16, 257
  u = torch.randn(b, k * d, l, device=device, requires_grad=True)
  delta = (0.5 * torch.randn(b, k * d, l, device=device)).requires_grad_()
  A = (-torch.rand(k * d, n, device=device) - 0.5).requires_grad_()
  B = torch.randn(b, k, n, l, device=device, requires_grad=True)
  C = torch.randn(b, k, n, l, device=device, requires_grad=True)
  D = torch.randn(k * d, device=device, requires_grad=True)
  bias = (0.1 * torch.randn(k * d, device=device)).requires_grad_()
  leaves = (u, delta, A, B, C, D, bias)
  out = {}
  for name, fn in (('cuda', selective_scan_fn), ('ref', selective_scan_ref)):
    y = fn(u, delta, A, B, C, D, delta_bias=bias, delta_softplus=True)
    grads = torch.autograd.grad(y.square().sum(), leaves)
    out[name] = (y.detach(), [g.detach() for g in grads])
  err_y = ((out['cuda'][0] - out['ref'][0]).abs().max() / (out['ref'][0].abs().max() + 1e-6)).item()
  err_g = max(((g1 - g2).abs().max() / (g2.abs().max() + 1e-6)).item()
              for g1, g2 in zip(out['cuda'][1], out['ref'][1]))
  ok = err_y < 1e-3 and err_g < 1e-2
  return {'ok': ok, 'max_rel_err_out': err_y, 'max_rel_err_grad': err_g}


def check_deeplab_e3(entry, a, device):
    import time
    import torch
    from absl import flags
    from nets import deeplabv3plus_resnet50
    from nets import journal_baselines as jb
    from nets.deeplabv3plus.backbones.resnet import LOADED_PRETRAINED
    from eval_lodo import build_net

    jb.set_lock_path(str(a.config))
    assert jb.lock_entry("deeplabv3plus") == entry, "DeepLab registry mismatch"
    digest = entry["weights_sha256"]

    registry = flags.FLAGS
    for name, value in (
        ("ckpt_resnet", str(a.ckpt_resnet)),
        ("ckpt_resnet_sha256", digest),
    ):
        if name not in registry:
            flags.DEFINE_string(name, value, "E3 preflight backbone weight argument")
    if not registry.is_parsed():
        registry(["e3_preflight"])
    registry.ckpt_resnet = str(a.ckpt_resnet)
    registry.ckpt_resnet_sha256 = digest

    before = len(LOADED_PRETRAINED)
    net = deeplabv3plus_resnet50(num_classes=3, pretrained_backbone=True)
    provenance = list(LOADED_PRETRAINED[before:])
    assert any(digest in str(item) for item in provenance), "DeepLab weight hash missing"

    old = net.backbone.conv1
    assert (old.in_channels, old.out_channels) == (3, 64)
    net.backbone.conv1 = torch.nn.Conv2d(
        5, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    net = net.to(device)
    probe = torch.randn(1, 5, 600, 600, device=device)
    net.eval()
    with torch.no_grad():
        y = net(probe)
        assert tuple(y.shape) == (1, 3, 600, 600)
        assert torch.isfinite(y).all()
    del y

    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    x = torch.randn(a.batch_size, 5, 600, 600, device=device)
    target = torch.randint(0, 3, (a.batch_size, 600, 600), device=device)
    target[:, 0, 0] = -1
    class_weights = torch.tensor([0.9, 1.0, 1.3], device=device, dtype=torch.float32)
    previous = net.backbone.conv1.weight.detach().clone()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = net(x)
    assert tuple(logits.shape) == (a.batch_size, 3, 600, 600)
    loss = torch.nn.functional.cross_entropy(
        logits.float(), target, weight=class_weights, ignore_index=-1
    )
    assert torch.isfinite(loss), "Non-finite DeepLab weighted CE"
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize(device)
    seconds = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    assert not torch.equal(previous, net.backbone.conv1.weight), "Optimizer update skipped"
    del opt, logits, loss, previous, x, target

    net.eval()
    with torch.no_grad():
        original = net(probe).cpu()
    assert torch.isfinite(original).all()
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    params = sum(p.numel() for p in net.parameters())
    del net
    torch.cuda.empty_cache()

    rebuilt = build_net(
        {"journal_baseline": "none", "segformer": False,
         "in_channels": 5, "num_classes": 3},
        device, str(a.config)
    )
    rebuilt.load_state_dict(state, strict=True)
    rebuilt.eval()
    with torch.no_grad():
        replay = rebuilt(probe).cpu()
    torch.testing.assert_close(replay, original, rtol=1e-4, atol=1e-5)
    return {
        "kind": "deeplabv3plus", "ok": True, "lock_errors": [],
        "pretrained_backbone_files": provenance, "params": params,
        "eval_logits_shape": list(replay.shape), "eval_finite": True,
        "train_loss_finite": True, "optimizer_update_verified": True,
        "train_step_peak_mem_gib": round(peak, 2),
        "train_step_s": round(seconds, 2), "eval_rebuild_strict_load": True,
        "reload_max_abs_diff": float((replay - original).abs().max()),
    }


def check_kind(kind, entry, a, device):
  if kind == "deeplabv3plus":
      return check_deeplab_e3(entry, a, device)
  rep = {'kind': kind}
  rep['lock_errors'] = jb.lock_errors(kind, entry)
  if rep['lock_errors']:
    return rep
  weights_path = getattr(a, entry['weights_arg']) if entry.get('weights_arg') else None
  if kind == 'mamba':
    rep['selective_scan_parity'] = scan_parity(device)
    if not rep['selective_scan_parity']['ok']:
      return rep
  net = jb.build_baseline(kind, in_channels=5, num_classes=3, pretrained=True, weights_path=weights_path).to(device)
  rep['init'] = {k: v for k, v in net.e3_report.items() if k != 'from_scratch'}
  rep['params'] = sum(p.numel() for p in net.parameters())
  net.eval()
  with torch.no_grad():
    y = net(torch.rand(1, 5, 600, 600, device=device))
  rep['eval_logits_shape'] = list(y.shape)
  rep['eval_finite'] = bool(torch.isfinite(y).all())
  net.train()
  opt = torch.optim.Adam(net.parameters(), lr=1e-6)
  scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
  if device.type == 'cuda':
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
  t0 = time.time()
  x = torch.rand(a.batch_size, 5, 600, 600, device=device)
  target = torch.randint(0, 3, (a.batch_size, 600, 600), device=device)
  # E3 weighted CE: match the official training dtype boundary.
  with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
    logits = net(x)
  ce_weights = torch.tensor([0.9, 1.0, 1.3], device=device, dtype=torch.float32)
  loss = torch.nn.functional.cross_entropy(
    logits.float(), target.long(), weight=ce_weights, ignore_index=-1)
  scaler.scale(loss).backward()
  scaler.step(opt)
  scaler.update()
  if device.type == 'cuda':
    torch.cuda.synchronize()
    rep['train_step_peak_mem_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
  rep['train_step_s'] = round(time.time() - t0, 2)
  rep['train_loss_finite'] = bool(torch.isfinite(loss).item())
  rebuilt = jb.build_baseline(kind, in_channels=5, num_classes=3, pretrained=False)
  rebuilt.load_state_dict(net.state_dict(), strict=True)
  rep['eval_rebuild_strict_load'] = True
  rep['ok'] = rep['eval_logits_shape'] == [1, 3, 600, 600] and rep['eval_finite'] and rep['train_loss_finite']
  del net, rebuilt, opt
  return rep


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--config', default='configs/lodo_q2.json')
  ap.add_argument('--ckpt_resnet', required=True)
  ap.add_argument('--baseline_weights', default='')
  ap.add_argument('--batch_size', type=int, default=8, help='protocol micro-batch (base run_config batch_size)')
  ap.add_argument('--only', default=','.join(KINDS))
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  cfg = json.loads(Path(a.config).read_text())
  jb.set_lock_path(a.config)
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  report = {'env': env_info(), 'config': a.config, 'batch_size': a.batch_size, 'checks': {}}
  try:
    report['ckpt_resnet'] = {'path': a.ckpt_resnet, 'sha256': verify_file(a.ckpt_resnet, cfg['ckpt_resnet']['sha256'])}
  except Exception as e:
    report['ckpt_resnet'] = {'path': a.ckpt_resnet, 'error': repr(e)}
  for kind in a.only.split(','):
    try:
      report['checks'][kind] = check_kind(kind, cfg['baselines'].get(kind), a, device)
    except Exception:
      report['checks'][kind] = {'kind': kind, 'ok': False, 'error': traceback.format_exc()}
    if device.type == 'cuda':
      torch.cuda.empty_cache()
  ok = 'error' not in report['ckpt_resnet'] and all(r.get('ok') for r in report['checks'].values())
  report['all_ok'] = ok
  Path(a.out).write_text(json.dumps(report, indent=2, default=str))
  print(json.dumps(report, indent=2, default=str))
  sys.exit(0 if ok else 1)


if __name__ == '__main__':
  main()
