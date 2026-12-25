# Copyright (c) 2023, Tri Dao, Albert Gu.
# SPDX-License-Identifier: Apache-2.0
# Vendored from state-spaces/mamba v2.3.2.post1 (commit a14b1dff0454a3bc27d9eb31355dc01e4b2490ec),
# mamba_ssm/ops/selective_scan_interface.py: SelectiveScanFn, selective_scan_fn, selective_scan_ref.
# Changes: einops.rearrange/repeat replaced by equivalent torch reshapes; complex-A paths removed
# (VM-UNet uses real A); the compiled kernel is imported lazily so this file never imports the
# rest of mamba_ssm (Mamba2/Mamba3/Triton modules are not needed by VM-UNet).
# The CUDA kernel itself is the `selective_scan_cuda` extension shipped by the mamba-ssm wheel
# built with MAMBA_KEEP_CUDA_BUILD=TRUE (see doc/README_E3_BASELINES.md).
import torch
import torch.nn.functional as F

_KERNEL = None


def kernel():
  global _KERNEL
  if _KERNEL is None:
    try:
      import selective_scan_cuda
    except ImportError as e:
      raise ImportError('selective_scan_cuda (CUDA extension of mamba-ssm) is not installed: build the pinned '
                        'mamba-ssm wheel with MAMBA_KEEP_CUDA_BUILD=TRUE (doc/README_E3_BASELINES.md)') from e
    _KERNEL = selective_scan_cuda
  return _KERNEL


class SelectiveScanFn(torch.autograd.Function):

  @staticmethod
  def forward(ctx, u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
              return_last_state=False):
    if u.stride(-1) != 1:
      u = u.contiguous()
    if delta.stride(-1) != 1:
      delta = delta.contiguous()
    if D is not None:
      D = D.contiguous()
    if B.stride(-1) != 1:
      B = B.contiguous()
    if C.stride(-1) != 1:
      C = C.contiguous()
    if z is not None and z.stride(-1) != 1:
      z = z.contiguous()
    if B.dim() == 3:
      B = B.unsqueeze(1)
      ctx.squeeze_B = True
    if C.dim() == 3:
      C = C.unsqueeze(1)
      ctx.squeeze_C = True
    out, x, *rest = kernel().fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
    ctx.delta_softplus = delta_softplus
    ctx.has_z = z is not None
    last_state = x[:, :, -1, 1::2]
    if not ctx.has_z:
      ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
      return out if not return_last_state else (out, last_state)
    ctx.save_for_backward(u, delta, A, B, C, D, z, delta_bias, x, out)
    out_z = rest[0]
    return out_z if not return_last_state else (out_z, last_state)

  @staticmethod
  def backward(ctx, dout, *args):
    if not ctx.has_z:
      u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
      z = None
      out = None
    else:
      u, delta, A, B, C, D, z, delta_bias, x, out = ctx.saved_tensors
    if dout.stride(-1) != 1:
      dout = dout.contiguous()
    du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = kernel().bwd(
        u, delta, A, B, C, D, z, delta_bias, dout, x, out, None, ctx.delta_softplus, False)
    dz = rest[0] if ctx.has_z else None
    dB = dB.squeeze(1) if getattr(ctx, 'squeeze_B', False) else dB
    dC = dC.squeeze(1) if getattr(ctx, 'squeeze_C', False) else dC
    return (du, ddelta, dA, dB, dC, dD if D is not None else None, dz,
            ddelta_bias if delta_bias is not None else None, None, None)


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
  return SelectiveScanFn.apply(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
  """Sequential pure-PyTorch reference (real A only). Used by the preflight parity test, NOT for
  training (it materialises B*D*L*N states)."""
  dtype_in = u.dtype
  u = u.float()
  delta = delta.float()
  if delta_bias is not None:
    delta = delta + delta_bias[..., None].float()
  if delta_softplus:
    delta = F.softplus(delta)
  batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
  B = B.float()
  C = C.float()
  if B.dim() == 4:
    B = B.repeat_interleave(dim // B.shape[1], dim=1)
  if C.dim() == 4:
    C = C.repeat_interleave(dim // C.shape[1], dim=1)
  x = A.new_zeros((batch, dim, dstate))
  ys = []
  deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
  if B.dim() == 3:
    deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
  else:
    deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
  last_state = None
  for i in range(u.shape[2]):
    x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
    if C.dim() == 3:
      y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
    else:
      y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
    if i == u.shape[2] - 1:
      last_state = x
    ys.append(y)
  y = torch.stack(ys, dim=2)
  out = y if D is None else y + u * D[:, None]
  if z is not None:
    out = out * F.silu(z)
  out = out.to(dtype=dtype_in)
  return out if not return_last_state else (out, last_state)
