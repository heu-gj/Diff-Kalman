"""Batched wxyz rotations and local error coordinates for inertial states."""
import math

import torch
from torch.nn import functional as F


def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(-1, 3, 3)


def exp_q(phi):
    half = phi.norm(dim=-1, keepdim=True) / 2
    return torch.cat((half.cos(), 0.5 * torch.sinc(half / math.pi) * phi), -1)


def multiply(q, r):
    w, v = q[:, :1], q[:, 1:]
    s, u = r[:, :1], r[:, 1:]
    return F.normalize(torch.cat((w*s - (v*u).sum(-1, True),
                                  w*u + s*v + torch.linalg.cross(v, u)), -1), dim=-1)


def rotation(q):
    S = skew(q[:, 1:])
    return torch.eye(3, device=q.device, dtype=q.dtype) + 2 * (q[:, :1, None]*S + S @ S)


def jr(phi):
    S = skew(phi)
    a = phi.norm(dim=-1)[:, None, None]
    b = torch.where(a < 1e-3, 1/6 - a.square()/120, (a-a.sin()) / a.clamp_min(1e-3)**3)
    return torch.eye(3, device=S.device, dtype=S.dtype) - 0.5*torch.sinc(a/(2*math.pi))**2*S + b*(S @ S)


def inject(x, dx):
    return torch.cat((x[:, :6]+dx[:, :6], multiply(x[:, 6:10], exp_q(dx[:, 6:9])),
                      x[:, 10:]+dx[:, 9:]), -1)


def difference(y, x):
    q = multiply(torch.cat((x[:, 6:7], -x[:, 7:10]), -1), y[:, 6:10])
    q = torch.where(q[:, :1] < 0, -q, q)
    v = q[:, 1:]
    a = 2 * torch.atan2(v.norm(dim=-1, keepdim=True), q[:, :1])
    return torch.cat((y[:, :6]-x[:, :6], v * a / v.norm(dim=-1, keepdim=True).clamp_min(1e-12),
                      y[:, 10:]-x[:, 10:]), -1)
