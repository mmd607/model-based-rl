"""SAC (Haarnoja et al. 2018), the model-free baseline, S seeds trained at once (the same implementation as in the
companion repository continuous-control-rl): tanh-squashed Gaussian policy, twin Q, entropy temperature tuned to a
target of -|A|. Time limits are truncations: targets bootstrap through them.
"""
from __future__ import annotations

import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Replay, bmlp, evaluate
from .envs import ENVS


def _fused(device):
    return dict(fused=True) if torch.device(device).type == "cuda" else {}


def _soft(target, src, tau):
    with torch.no_grad():
        torch._foreach_lerp_(list(target.parameters()), list(src.parameters()), tau)


def _mse(q, y):                                    # mean over the batch, summed over seeds
    return ((q - y) ** 2).mean(-1).sum()


class Critic(nn.Module):
    def __init__(self, S, od, ad, twin=True):
        super().__init__()
        self.q = nn.ModuleList([bmlp(S, od + ad, 1) for _ in range(2 if twin else 1)])

    def forward(self, o, a):
        x = torch.cat([o, a], -1)
        return [q(x).squeeze(-1) for q in self.q]


class SquashedGaussian(nn.Module):
    def __init__(self, S, od, ad):
        super().__init__()
        self.net = bmlp(S, od, 2 * ad)

    def forward(self, o, deterministic=False):
        mu, log_std = self.net(o).chunk(2, -1)
        if deterministic:
            return torch.tanh(mu), None
        log_std = log_std.clamp(-5, 2)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        u = mu + std * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)       # log |d tanh / du|, stable form
        return a, logp


class SAC:
    def __init__(self, S, od, ad, device, lr=3e-4, gamma=0.99, tau=0.005, twin=True):
        self.actor = SquashedGaussian(S, od, ad).to(device)
        self.critic = Critic(S, od, ad, twin).to(device)
        self.target = copy.deepcopy(self.critic)
        self.log_alpha = torch.zeros(S, 1, device=device, requires_grad=True)
        self.target_entropy = -float(ad)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr, **_fused(device))
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr, **_fused(device))
        self.opt_t = torch.optim.Adam([self.log_alpha], lr, **_fused(device))
        self.gamma, self.tau = gamma, tau

    def act(self, o, explore):
        return self.actor(o, deterministic=not explore)[0]

    def update(self, batch, step):
        o, a, r, o2, d = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            q2 = torch.stack(self.target(o2, a2)).min(0).values - alpha * logp2
            y = r + self.gamma * (1 - d) * q2
        loss_c = sum(_mse(q, y) for q in self.critic(o, a))
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()

        an, logp = self.actor(o)
        qn = torch.stack(self.critic(o, an)).min(0).values
        loss_a = (alpha * logp - qn).mean(-1).sum()
        self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()
        loss_t = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean(-1).sum()
        self.opt_t.zero_grad(); loss_t.backward(); self.opt_t.step()
        _soft(self.target, self.critic, self.tau)

    @torch.no_grad()
    def q_estimate(self, o):
        a, _ = self.actor(o)
        return self.critic(o, a)[0]                            # first critic, as in Fujimoto et al.

    def soft_bonus(self, logp):
        return -self.log_alpha.exp() * logp


VARIANTS = {"SAC": lambda S, od, ad, dev: SAC(S, od, ad, dev)}


def train(variant, env_name, steps, S=5, device="cpu", start=2_000, batch=256, n_evals=20, seed=0,
          log=print):
    """Train S independent seeds of one agent at once (they differ in initialisation, exploration and minibatches)."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    E = ENVS[env_name]
    env = E(S, dev, seed)
    agent = VARIANTS[variant](S, E.obs_dim, E.act_dim, dev)
    buf = Replay(S, E.obs_dim, E.act_dim, steps, dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    o = env.reset()
    curve, t0 = [], time.time()
    every = max(1, steps // n_evals)
    for step in range(1, steps + 1):
        if step <= start:
            a = torch.rand(S, E.act_dim, device=dev, generator=gen) * 2 - 1
        else:
            with torch.no_grad():
                a = agent.act(o[:, None], explore=True)[:, 0]
        o2, r, term, trunc = env.step(a)
        buf.add(o, a, r, o2, term)
        if E.penalty or step % E.horizon == 0:      # no terminal states here: avoid a GPU sync per step
            o = env.reset_where(term | trunc)
        else:
            o = o2
        if step > start:
            agent.update(buf.sample(batch, gen), step)
        if step % every == 0:
            ret = evaluate(env_name, lambda x: agent.act(x, explore=False), S, device=dev).mean(-1)
            pt = dict(step=step, seconds=time.time() - t0, ret=ret.tolist())
            curve.append(pt)
            msg = f"  {variant:13s} {env_name:8s} step {step:7d}  return {ret.mean():9.2f} (seeds {ret.min():.1f}..{ret.max():.1f})"
            log(msg + f"  ({pt['seconds']:.0f}s)")
    final = evaluate(env_name, lambda x: agent.act(x, explore=False), S, n=1000, seed=123, device=dev).mean(-1)
    return dict(curve=curve, final=final.tolist(), seconds=time.time() - t0)
