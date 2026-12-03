"""P1 smoke test + cost profile for the LLR source controls (none / raw / f1 / encoder_h2).

Checks forward shape, finite loss, non-zero gradients on the low-level branch, strict
state_dict round trip, and reports params / extra params / MACs (thop) / latency.
No labels or dataset are touched (synthetic input).

  python src/scripts/llr_control_smoke.py --backbone b2 --pretrained --size 600 --out smoke.json
"""
import argparse, copy, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from nets import SegFormer5Band

SOURCES = ('none', 'raw', 'f1', 'encoder_h2')


def build(source, a):
  return SegFormer5Band(num_classes=3, pretrained_backbone=a.pretrained, in_channels=5,
                        use_low_level_refine=True, use_multiscale_fusion=True,
                        llr_source=source, backbone=a.backbone)


def macs(model, x):
  try:
    from thop import profile
  except ImportError:
    return None
  m = copy.deepcopy(model).eval()
  with torch.no_grad():
    total, _ = profile(m, inputs=(x,), verbose=False)
  return float(total)


def latency(model, x, device, warmup, runs):
  model.eval()
  times = []
  with torch.no_grad():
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


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--backbone', default='b2', choices=['b0', 'b1', 'b2'])
  ap.add_argument('--pretrained', action='store_true')
  ap.add_argument('--size', type=int, default=600)
  ap.add_argument('--warmup', type=int, default=5)
  ap.add_argument('--runs', type=int, default=20)
  ap.add_argument('--out', default='')
  a = ap.parse_args()
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  report = {'backbone': a.backbone, 'size': a.size, 'device': device, 'pretrained': a.pretrained,
            'sources': {}}
  x = torch.randn(1, 5, a.size, a.size)
  for source in SOURCES:
    torch.manual_seed(0)
    model = build(source, a)
    model.train()
    out = model(torch.randn(2, 5, a.size, a.size))
    assert out.shape == (2, 3, a.size, a.size), out.shape
    loss = out.square().mean()
    loss.backward()
    assert torch.isfinite(loss).item()
    branch = [p for n, p in model.named_parameters() if n.startswith('low_level')]
    if source != 'none':
      assert branch and all(p.grad is not None and p.grad.abs().sum() > 0 for p in branch), \
          f'{source}: dead low-level branch gradient'
    clone = build(source, a)
    clone.load_state_dict(model.state_dict(), strict=True)
    model = model.eval()
    params = sum(p.numel() for p in model.parameters())
    report['sources'][source] = {
        'params': params,
        'branch_params': sum(p.numel() for p in branch),
        'macs': macs(model, x),
        'latency_ms_median': latency(model.to(device), x.to(device), device, a.warmup, a.runs)}
    print(source, report['sources'][source], flush=True)
  base = report['sources']['none']
  for source, r in report['sources'].items():
    r['extra_params_vs_none'] = r['params'] - base['params']
    r['extra_macs_vs_none'] = None if r['macs'] is None else r['macs'] - base['macs']
  raw = report['sources']['raw']
  enc = report['sources']['encoder_h2']
  report['encoder_h2_vs_raw_extra_param_ratio'] = enc['extra_params_vs_none'] / max(raw['extra_params_vs_none'], 1)
  if raw['extra_macs_vs_none'] and enc['extra_macs_vs_none'] is not None:
    report['encoder_h2_vs_raw_extra_macs_ratio'] = enc['extra_macs_vs_none'] / raw['extra_macs_vs_none']
  print(json.dumps(report, indent=2))
  if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
