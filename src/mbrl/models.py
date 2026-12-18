"""Learned dynamics models, batched over seeds (S) and ensemble members (E): every layer holds S * E weight matrices.

D    one deterministic network trained with squared error
DE   an ensemble of E deterministic networks, each on its own bootstrap resample of the data
PE   an ensemble of E probabilistic networks (Gaussian over the change in observation, trained by negative
     log-likelihood with learned soft bounds on the log-variance, as in PETS, Chua et al. 2018)

All predict the change o' - o from normalised (o, a); input and target statistics are recomputed from each seed's
data before every training phase.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import bmlp


class Dynamics(nn.Module):
    def __init__(self, S, E, od, ad, probabilistic, hidden=(200, 200, 200), lr=1e-3, wd=1e-5):
        super().__init__()
        self.S, self.E, self.od, self.ad, self.prob = S, E, od, ad, probabilistic
        self.net = bmlp(S * E, od + ad, 2 * od if probabilistic else od, hidden, nn.SiLU)
        if probabilistic:
            self.max_lv = nn.Parameter(torch.full((S * E, 1, od), 0.5))
            self.min_lv = nn.Parameter(torch.full((S * E, 1, od), -10.0))
        for k in ("in_mu", "in_sd", "out_mu", "out_sd"):
            self.register_buffer(k, torch.zeros(S * E, 1, od + ad if k.startswith("in") else od))
        self.opt = torch.optim.AdamW(self.parameters(), lr, weight_decay=wd)

    def _raw(self, o, a):
        x = (torch.cat([o, a.clamp(-1, 1)], -1) - self.in_mu) / self.in_sd
        y = self.net(x)
        if not self.prob:
            return y, None
        mu, lv = y.chunk(2, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        lv = self.min_lv + F.softplus(lv - self.min_lv)
        return mu, lv

    def forward(self, o, a, sample=True):
        """o: (S * E, B, od) -> next observation. Probabilistic members sample their Gaussian when sample=True."""
        mu, lv = self._raw(o, a)
        if lv is not None and sample:
            mu = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return o + mu * self.out_sd + self.out_mu

    def fit(self, o, a, o2, steps, batch=256, gen=None):
        """o, a, o2: (S, N, d) per-seed data. Each member sees its own bootstrap resample (except E = 1)."""
        S, N = o.shape[:2]
        E = self.E
        rep = lambda z: z.repeat_interleave(E, 0)                       # (S * E, N, d)
        O, Aa, D = rep(o), rep(a.clamp(-1, 1)), rep(o2 - o)
        x = torch.cat([O, Aa], -1)
        with torch.no_grad():
            self.in_mu.copy_(x.mean(1, keepdim=True)); self.in_sd.copy_(x.std(1, keepdim=True) + 1e-6)
            self.out_mu.copy_(D.mean(1, keepdim=True)); self.out_sd.copy_(D.std(1, keepdim=True) + 1e-6)
        boot = (torch.randint(0, N, (S * E, N), device=o.device, generator=gen) if E > 1
                else torch.arange(N, device=o.device)[None].expand(S * E, N))
        ar = torch.arange(S * E, device=o.device)[:, None]
        Y = (D - self.out_mu) / self.out_sd
        for _ in range(steps):
            j = boot[ar, torch.randint(0, N, (S * E, batch), device=o.device, generator=gen)]
            mu, lv = self._raw(O[ar, j], Aa[ar, j])
            y = Y[ar, j]
            if lv is None:
                loss = ((mu - y) ** 2).mean((1, 2)).sum()
            else:
                loss = (((mu - y) ** 2) * torch.exp(-lv) + lv).mean((1, 2)).sum()
                loss = loss + 0.01 * (self.max_lv.sum() - self.min_lv.sum())
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        return loss.item() / (S * E)


MODELS = {
    "D": lambda S, od, ad: Dynamics(S, 1, od, ad, probabilistic=False),
    "DE": lambda S, od, ad: Dynamics(S, 5, od, ad, probabilistic=False),
    "PE": lambda S, od, ad: Dynamics(S, 5, od, ad, probabilistic=True),
}
