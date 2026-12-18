"""The benchmark behind the README. 5 seeds per agent (trained together).

    pendulum  MPC with the true simulator, PETS (PE), DE, D for 15 episodes; SAC for 30,000 steps
    cartpole  the same for 30 episodes and SAC for 150,000 steps; then, on the data PETS collected, how the
              open-loop prediction error of D, DE and PE grows with the number of steps predicted ahead, and whether
              PE's spread tracks its actual error
"""
from __future__ import annotations

import time

import torch

from . import planner, sac
from .envs import ENVS
from .models import MODELS

STAGES = ["pendulum", "cartpole"]
EPISODES = {"Pendulum": 15, "CartPole": 30}
SAC_STEPS = {"Pendulum": 30_000, "CartPole": 150_000}


@torch.no_grad()
def compounding(env_name, data, S, device, H=30, train_steps=3_000, holdout=3, log=print, quick=False):
    """Train D, DE and PE from scratch on all but the last `holdout` episodes of each seed's data; from every step of
    the held-out episodes, predict H steps ahead open-loop with the recorded actions. Error = RMS over observation
    dimensions, each scaled by its standard deviation in the training data."""
    E = ENVS[env_name]
    dev = torch.device(device)
    o, a, o2 = (z.to(dev) for z in data)
    T = E.horizon
    cut = o.shape[1] - holdout * T
    sd = o[:, :cut].std(1, keepdim=True)                                       # (S, 1, od)
    out = {}
    gen = torch.Generator(device=dev).manual_seed(7)
    for name in ["D", "DE", "PE"]:
        torch.manual_seed(0)
        m = MODELS[name](S, E.obs_dim, E.act_dim).to(dev)
        with torch.enable_grad():
            m.fit(o[:, :cut], a[:, :cut], o2[:, :cut], 100 if quick else train_steps, gen=gen)
        errs, spreads = torch.zeros(H, device=dev), torch.zeros(H, device=dev)
        count = 0
        for ep in range(holdout):
            base = cut + ep * T
            starts = torch.arange(0, T - H, 5, device=dev)
            x = o[:, base + starts]                                            # (S, B, od)
            B = x.shape[1]
            x = x.repeat_interleave(m.E, 0)                                    # (S * E, B, od)
            for k in range(H):
                act = a[:, base + starts + k].repeat_interleave(m.E, 0)
                x = m(x, act)
                truth = o2[:, base + starts + k]                               # (S, B, od)
                pred = x.view(S, m.E, B, -1)
                err = ((pred.mean(1) - truth) / sd).pow(2).mean(-1).sqrt()     # (S, B)
                errs[k] += err.mean()
                if m.E > 1:
                    spreads[k] += (pred.std(1) / sd).pow(2).mean(-1).sqrt().mean()
            count += 1
        out[name] = dict(error=(errs / count).tolist(), spread=(spreads / count).tolist())
        e = out[name]["error"]
        log(f"  {name:3s} error at 1 / {len(e) // 3} / {len(e)} steps: {e[0]:.3f} / {e[len(e) // 3 - 1]:.3f} / "
            f"{e[-1]:.3f}" + (f"  spread at {len(e)}: {out[name]['spread'][-1]:.3f}" if m.E > 1 else ""))
    return out


def run(quick=False, device=None, log=print, only=None):
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    S = 2 if quick else 5
    res = dict(config=dict(device=dev, seeds=S, quick=quick, plan=planner.PLAN, episodes=EPISODES,
                           sac_steps=SAC_STEPS), seconds={})
    for stage in only or STAGES:
        t0 = time.time()
        env_name = {"pendulum": "Pendulum", "cartpole": "CartPole"}[stage]
        log(f"== {stage}")
        eps = 3 if quick else EPISODES[env_name]
        runs, pe_data = {}, None
        for v in ["true model", "PE", "DE", "D"]:
            runs[v], data, _ = planner.run(env_name, v, eps, S=S, device=dev, log=log)
            if v == "PE":
                pe_data = data
            log(f"{env_name} {v}: last episode {sum(runs[v]['returns'][-1]) / S:.2f}")
        steps = 3_000 if quick else SAC_STEPS[env_name]
        runs["SAC"] = sac.train("SAC", env_name, steps, S=S, device=dev, start=500 if quick else 2_000, log=log)
        log(f"{env_name} SAC final {sum(runs['SAC']['final']) / S:.2f}")
        res[stage] = dict(runs=runs)
        if stage == "cartpole" or quick:
            res[stage]["compounding"] = compounding(env_name, pe_data, S, dev, holdout=1 if quick else 3,
                                                    H=10 if quick else 30, log=log, quick=quick)
        res["seconds"][stage] = time.time() - t0
    res["total_seconds"] = sum(res["seconds"].values())
    return res
