"""P0/P1 smoke test + cost profile for LLR source controls.

Configs: baseline (use_low_level_refine=False), none (decoder-only H/2), raw, f1, encoder_h2.
Checks forward shape (2,3,S,S), finite loss, finite non-zero gradients of the low-level branch
(raw/f1/encoder_h2), strict state_dict round trip, then reports params / MACs / latency and the
extra cost over both baseline and none. Synthetic input only; no labels/dataset are touched.

  python src/scripts/llr_control_smoke.py --backbone b2 --pretrained --size 600 \
      --warmup 10 --runs 30 --out smoke.json
"""
import argparse, copy, gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from nets import SegFormer5Band

SOURCES = ('baseline', 'none', 'raw', 'f1', 'encoder_h2', 'raw_rgb')
BRANCH_SOURCES = ('raw', 'f1', 'encoder_h2', 'raw_rgb')


def check_raw_rgb(model, a, device):
  """Hook-based checks on the real forward path of raw_rgb."""
  seen = {}
  h1 = model.encoder.register_forward_pre_hook(lambda m, args: seen.__setitem__('enc', args[0].detach().clone()))
  h2 = model.low_level.register_forward_pre_hook(lambda m, args: seen.__setitem__('llr', args[0].detach().clone()))
  try:
    model.train()
    x = torch.randn(1, 5, a.size, a.size, device=device)
    x_ref = x.clone()
    out = model(x)
    assert torch.equal(x, x_ref), 'raw_rgb mutated the input tensor'
    assert torch.equal(seen['enc'], x_ref), 'encoder did not receive the full 5-band input'
    assert torch.equal(seen['llr'][:, :3], x_ref[:, :3]), 'LLR branch RGB input altered'
    assert seen['llr'][:, 3:].abs().sum() == 0, 'LLR branch NIR/RE input is not zero'
    out.float().square().mean().backward()
    conv = next(p for n, p in model.named_parameters() if n.startswith('low_level') and p.ndim == 4)
    assert conv.shape[1] == 5, conv.shape
    assert conv.grad[:, 3:].abs().sum() == 0, 'NIR/RE branch weights received gradient'
    assert conv.grad[:, :3].abs().sum() > 0, 'RGB branch weights received no gradient'
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
      x2 = x.clone()
      x2[:, 3:] += 1.0
      model(x2)
      assert torch.equal(seen['enc'][:, 3:], x2[:, 3:]), 'encoder must see changed NIR/RE'
      assert torch.equal(seen['llr'], torch.cat((x2[:, :3], torch.zeros_like(x2[:, 3:])), dim=1))
      llr_a = model.low_level(seen['llr']).clone()
      model(x_ref)
      assert torch.equal(llr_a, model.low_level(seen['llr'])), 'branch output depends on NIR/RE'
  finally:
    h1.remove()
    h2.remove()


def build(source, a):
  return SegFormer5Band(num_classes=3, pretrained_backbone=a.pretrained, in_channels=5,
                        use_low_level_refine=source != 'baseline', use_multiscale_fusion=True,
                        llr_source='none' if source == 'baseline' else source, backbone=a.backbone)


def count_macs(model, x):
  """Returns (macs, note). THOP skips unsupported ops (e.g. attention matmuls) -> a lower bound."""
  try:
    from thop import profile
  except ImportError:
    return None, 'thop not installed'
  m = copy.deepcopy(model).eval()
  with torch.no_grad():
    total, _ = profile(m, inputs=(x,), verbose=False)
  del m
  return float(total), ('THOP lower bound: attention matmuls / interpolate / unsupported ops '
                        'are not counted; do not report as complete FLOPs')


def latency(model, x, device, warmup, runs, amp):
  model.eval()
  times = []
  with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
    for i in range(warmup + runs):
      if device == 'cuda':
        torch.cuda.synchronize()
      t = time.perf_counter()
      model(x)
      if device == 'cuda':
        torch.cuda.synchronize()
      if i >= warmup:
        times.append(time.perf_counter() - t)
  times.sort()
  return 1000 * times[len(times) // 2]


def check_train_step(model, source, a, device, amp):
  model.train()
  x = torch.randn(2, 5, a.size, a.size, device=device)
  with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
    out = model(x)
    loss = out.float().square().mean()
  assert out.shape == (2, 3, a.size, a.size), out.shape
  assert torch.isfinite(loss).item(), 'non-finite loss'
  loss.backward()
  branch = [p for n, p in model.named_parameters() if n.startswith('low_level')]
  if source in BRANCH_SOURCES:
    assert branch, f'{source}: no low-level parameters'
    for p in branch:
      assert p.grad is not None and torch.isfinite(p.grad).all(), f'{source}: non-finite grad'
    assert any(p.grad.abs().sum() > 0 for p in branch), f'{source}: dead low-level branch'
  model.zero_grad(set_to_none=True)
  return sum(p.numel() for p in branch)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--backbone', default='b2', choices=['b0', 'b1', 'b2'])
  ap.add_argument('--pretrained', action='store_true')
  ap.add_argument('--size', type=int, default=600)
  ap.add_argument('--warmup', type=int, default=10)
  ap.add_argument('--runs', type=int, default=30)
  ap.add_argument('--max_cost_ratio', type=float, default=1.10,
                  help='encoder_h2 extra cost vs raw extra cost must be within [1/r, r] (params and MACs)')
  ap.add_argument('--out', default='')
  a = ap.parse_args()
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  report = {'backbone': a.backbone, 'size': a.size, 'device': device, 'precision': 'fp32',
            'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'torch': torch.__version__, 'pretrained': a.pretrained,
            'train_check_batch': 2, 'latency_batch': 1, 'warmup': a.warmup, 'runs': a.runs,
            'sources': {}, 'status': 'FAIL', 'reasons': []}
  x1 = torch.randn(1, 5, a.size, a.size, device=device)
  for source in SOURCES:
    torch.manual_seed(0)
    model = build(source, a).to(device)
    amp = False
    try:
      branch_params = check_train_step(model, source, a, device, amp)
    except torch.cuda.OutOfMemoryError:
      model.zero_grad(set_to_none=True)
      torch.cuda.empty_cache()
      amp = True  # AMP fallback as in the old protocol; training batch size is NOT changed
      report['precision'] = 'fp32 (OOM at batch 2) -> amp fp16 fallback'
      branch_params = check_train_step(model, source, a, device, amp)
    clone = build(source, a)
    clone.load_state_dict(model.state_dict(), strict=True)
    del clone
    if source == 'raw_rgb':
      check_raw_rgb(model, a, device)
    model.eval()
    macs, note = count_macs(model, x1)
    report['sources'][source] = {
        'params': sum(p.numel() for p in model.parameters()), 'branch_params': branch_params,
        'macs': macs, 'macs_note': note, 'amp': amp,
        'latency_ms_median': latency(model, x1, device, a.warmup, a.runs, amp)}
    print(source, report['sources'][source], flush=True)
    del model
    gc.collect()
    if device == 'cuda':
      torch.cuda.empty_cache()

  for ref in ('baseline', 'none'):
    base = report['sources'][ref]
    for r in report['sources'].values():
      r[f'extra_params_vs_{ref}'] = r['params'] - base['params']
      r[f'extra_macs_vs_{ref}'] = (None if r['macs'] is None or base['macs'] is None
                                   else r['macs'] - base['macs'])
  raw, enc = report['sources']['raw'], report['sources']['encoder_h2']
  rgb = report['sources']['raw_rgb']
  if rgb['params'] != raw['params']:
    report['reasons'].append(f"raw_rgb params {rgb['params']} != raw {raw['params']}")
  if a.backbone == 'b2' and raw['params'] != 24607827:
    report['reasons'].append(f"raw params {raw['params']} != 24,607,827 (Cell 1-21 reference)")
  if rgb['macs'] is None or raw['macs'] is None:
    report['reasons'].append('MACs missing (install thop): raw_rgb == raw MACs not verified')
  elif rgb['macs'] != raw['macs']:
    report['reasons'].append(f"raw_rgb MACs {rgb['macs']} != raw {raw['macs']}")
  # raw LLR extra cost is measured against 'none' (same refine decoder, no low-level input)
  p_ratio = enc['extra_params_vs_none'] / max(raw['extra_params_vs_none'], 1)
  report['encoder_h2_vs_raw_extra_params_ratio'] = p_ratio
  m_ratio = None
  if raw['extra_macs_vs_none'] and enc['extra_macs_vs_none'] is not None:
    m_ratio = enc['extra_macs_vs_none'] / raw['extra_macs_vs_none']
  report['encoder_h2_vs_raw_extra_macs_ratio'] = m_ratio
  lo, hi = 1 / a.max_cost_ratio, a.max_cost_ratio
  if m_ratio is None:
    report['reasons'].append('MACs missing (install thop): cost-equivalence not verified')
  elif not lo <= m_ratio <= hi:
    report['reasons'].append(f'MACs ratio {m_ratio:.3f} outside [{lo:.2f},{hi:.2f}]')
  if not lo <= p_ratio <= hi:
    report['reasons'].append(f'params ratio {p_ratio:.3f} outside [{lo:.2f},{hi:.2f}]')
  report['status'] = 'PASS' if not report['reasons'] else 'FAIL'
  print(json.dumps(report, indent=2))
  print('SMOKE', report['status'], report['reasons'])
  if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
  sys.exit(0 if report['status'] == 'PASS' else 1)


if __name__ == '__main__':
  main()
