"""Seed-batched networks, replay buffer and evaluation.

Every agent trains S independent seeds at once. Each layer holds S weight matrices and applies them with one
batched matrix multiply, so tensors have shape (S, batch, features). The seeds share nothing: losses are summed over
seeds, so each seed's parameters receive exactly the gradient of its own loss, and Adam is elementwise. This removes
the per-step kernel-launch overhead that dominates small-network RL on a GPU, at no cost in independence.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .envs import ENVS


class BLinear(nn.Module):
    """S independent linear layers (PyTorch's default nn.Linear initialisation for each)."""

    def __init__(self, S, i, o, gain=None):
        super().__init__()
        bound = 1 / math.sqrt(i)
        self.w = nn.Parameter(torch.empty(S, i, o).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(S, 1, o).uniform_(-bound, bound))
        if gain is not None:
            for s in range(S):
                nn.init.orthogonal_(self.w.data[s], gain)
            self.b.data.zero_()

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


def bmlp(S, i, o, hidden=(256, 256), act=nn.ReLU, out_gain=None, gain=None):
    layers, d = [], i
    for h in hidden:
        layers += [BLinear(S, d, h, gain), act()]
        d = h
    return nn.Sequential(*layers, BLinear(S, d, o, out_gain))


class Replay:
    """One buffer per seed, filled in lockstep (all seeds' environments step together)."""

    def __init__(self, S, obs_dim, act_dim, size, device):
        z = lambda *s: torch.zeros(S, size, *s, device=device)
        self.o, self.a, self.r, self.o2, self.d = z(obs_dim), z(act_dim), z(), z(obs_dim), z()
        self.S, self.size, self.n = S, size, 0
        self.ar = torch.arange(S, device=device)[:, None]

    def add(self, o, a, r, o2, d):                          # each (S, ...) for one step
        i = self.n % self.size
        self.o[:, i], self.a[:, i], self.r[:, i], self.o2[:, i], self.d[:, i] = o, a, r, o2, d.float()
        self.n += 1

    def sample(self, B, gen):
        i = torch.randint(0, min(self.n, self.size), (self.S, B), device=self.o.device, generator=gen)
        return self.o[self.ar, i], self.a[self.ar, i], self.r[self.ar, i], self.o2[self.ar, i], self.d[self.ar, i]


@torch.no_grad()
def evaluate(env_name, act_fn, S, n=64, seed=10_000, device="cpu"):
    """Deterministic policies of S seeds, n episodes each, all in parallel. Every seed sees the same n initial
    states (common random numbers). act_fn maps (S, n, obs) to (S, n, act). Returns (S, n) undiscounted returns."""
    E = ENVS[env_name]
    init = E(n, device, seed)
    init.reset()
    env = E(S * n, device, seed)
    env.state = init.state.repeat(S, 1)
    o = env.obs()
    total = torch.zeros(S * n, device=env.device)
    alive = torch.ones(S * n, dtype=torch.bool, device=env.device)
    for _ in range(E.horizon):
        a = act_fn(o.view(S, n, -1)).reshape(S * n, -1)
        o, r, term, _ = env.step(a)
        total += r * alive
        alive &= ~term
    return total.view(S, n).cpu()
