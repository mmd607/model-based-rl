"""Model-predictive control with the cross-entropy method, and the model-based training loop.

At every step, for each seed: sample P action sequences of length H from a Gaussian, roll each through the model
(with an ensemble, one particle per member: member k always propagates particle k, "TS-infinity" in PETS), score the
mean predicted return with the known reward function, refit the Gaussian to the top K, repeat; execute the first
action of the final mean and shift the plan by one step for the next decision.
"""
from __future__ import annotations

import time

import torch

from .envs import ENVS
from .models import MODELS
from .tasks import reward, true_step

PLAN = {"Pendulum": dict(H=25, P=400, K=40, iters=5), "CartPole": dict(H=30, P=400, K=40, iters=5)}


class CEM:
    def __init__(self, env_name, S, model, device, H, P, K, iters, momentum=0.1):
        self.env, self.S, self.model, self.dev = env_name, S, model, device
        self.H, self.P, self.K, self.iters, self.mom = H, P, K, iters, momentum
        self.ad = ENVS[env_name].act_dim
        self.E = model.E if model is not None else 1
        self.mean = torch.zeros(S, H, self.ad, device=device)

    @torch.no_grad()
    def returns(self, o, seqs):
        """o: (S, od); seqs: (S, P, H, ad) -> predicted return (S, P), averaged over the E particles."""
        S, P, E = self.S, self.P, self.E
        x = o[:, None, None].expand(S, E, P, -1).reshape(S * E, P, -1)
        a_all = seqs[:, None].expand(S, E, P, self.H, self.ad).reshape(S * E, P, self.H, self.ad)
        total = torch.zeros(S * E, P, device=self.dev)
        for t in range(self.H):
            a = a_all[:, :, t]
            x2 = true_step(self.env, x, a) if self.model is None else self.model(x, a)
            total += reward(self.env, x, a, x2)
            x = x2
        total = torch.nan_to_num(total, nan=-1e6)
        return total.view(S, E, P).mean(1)

    @torch.no_grad()
    def act(self, o, gen):
        mean, std = self.mean, torch.full_like(self.mean, 0.5)
        for _ in range(self.iters):
            eps = torch.randn(self.S, self.P, self.H, self.ad, device=self.dev, generator=gen)
            seqs = (mean[:, None] + std[:, None] * eps).clamp(-1, 1)
            ret = self.returns(o, seqs)
            elite = seqs.gather(1, ret.topk(self.K, 1).indices[..., None, None].expand(-1, -1, self.H, self.ad))
            mean = self.mom * mean + (1 - self.mom) * elite.mean(1)
            std = self.mom * std + (1 - self.mom) * elite.std(1)
        a = mean[:, 0]
        self.mean = torch.cat([mean[:, 1:], torch.zeros_like(mean[:, :1])], 1)
        return a

    def reset(self):
        self.mean.zero_()


def run(env_name, variant, episodes, S=5, device="cpu", seed=0, train_steps=(200, 5), log=print):
    """variant: 'true model' or a key of MODELS. The first episode uses random actions (for 'true model' too, so
    the curves line up). Returns the undiscounted return of every episode the agent actually ran, per seed."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    E = ENVS[env_name]
    env = E(S, dev, seed)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    model = None if variant == "true model" else MODELS[variant](S, E.obs_dim, E.act_dim).to(dev)
    planner = CEM(env_name, S, model, dev, **PLAN[env_name])
    O, A, O2 = [], [], []
    rets, times, t0, model_loss = [], [], time.time(), []
    for ep in range(episodes):
        if ep > 0 and model is not None:
            o_, a_, o2_ = (torch.cat(z, 1) for z in (O, A, O2))
            N = o_.shape[1]
            steps = max(train_steps[0], train_steps[1] * N // 256)
            model_loss.append(model.fit(o_, a_, o2_, steps, gen=gen))
        o = env.reset()
        planner.reset()
        ret = torch.zeros(S, device=dev)
        eo, ea, eo2 = [], [], []
        for _ in range(E.horizon):
            a = (torch.rand(S, E.act_dim, device=dev, generator=gen) * 2 - 1) if ep == 0 else planner.act(o, gen)
            o2, r, _, _ = env.step(a)
            eo.append(o); ea.append(a); eo2.append(o2)
            ret += r
            o = o2
        O.append(torch.stack(eo, 1)); A.append(torch.stack(ea, 1)); O2.append(torch.stack(eo2, 1))
        rets.append(ret.tolist())
        times.append(time.time() - t0)
        log(f"  {variant:10s} {env_name:8s} episode {ep + 1:3d}  return {ret.mean():8.2f} "
            f"(seeds {ret.min():.1f}..{ret.max():.1f})  ({time.time() - t0:.0f}s)")
    data = tuple(torch.cat(z, 1).cpu() for z in (O, A, O2))
    return dict(returns=rets, times=times, steps=[(k + 1) * E.horizon for k in range(episodes)], seconds=time.time() - t0,
                model_loss=model_loss), data, model
