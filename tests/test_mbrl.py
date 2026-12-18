import math

import torch

from mbrl.envs import CartPole, Pendulum
from mbrl.experiments import compounding
from mbrl.models import Dynamics
from mbrl import planner
from mbrl.planner import CEM, run
from mbrl.tasks import reward, true_step


def _rollout(E, n=64, steps=40, seed=0):
    env = E(n, "cpu", seed)
    o = env.reset()
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        a = torch.rand(n, E.act_dim, generator=g) * 2 - 1
        o2, r, _, _ = env.step(a)
        yield o, a, o2, r
        o = o2


def test_planner_reward_equals_environment_reward():
    for name, E in [("Pendulum", Pendulum), ("CartPole", CartPole)]:
        for o, a, o2, r in _rollout(E):
            assert torch.allclose(reward(name, o, a, o2), r, atol=1e-5)


def test_true_model_equals_environment():
    for name, E in [("Pendulum", Pendulum), ("CartPole", CartPole)]:
        for o, a, o2, _ in _rollout(E, steps=10):
            assert torch.allclose(true_step(name, o, a), o2, atol=1e-4)


def test_probabilistic_model_learns_noise_level_and_dynamics():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    S, N = 2, 4000
    o = torch.randn(S, N, 3, generator=g)
    a = torch.rand(S, N, 1, generator=g) * 2 - 1
    noise = torch.tensor([0.05, 0.2])[:, None, None]             # seed 0 and seed 1 have different noise levels
    o2 = o + 0.3 * torch.tanh(o) + 0.5 * a + noise * torch.randn(S, N, 3, generator=g)
    m = Dynamics(S, 2, 3, 1, probabilistic=True, hidden=(64, 64))
    m.fit(o, a, o2, 1500, gen=g)
    with torch.no_grad():
        x = o[:, :500].repeat_interleave(2, 0)
        mu, lv = m._raw(x, a[:, :500].repeat_interleave(2, 0))
        sd = (0.5 * lv).exp() * m.out_sd                               # predicted noise std, original units
        pred = m(x, a[:, :500].repeat_interleave(2, 0), sample=False)
    true_mean = (o + 0.3 * torch.tanh(o) + 0.5 * a)[:, :500].repeat_interleave(2, 0)
    assert (pred - true_mean).abs().mean() < 0.05
    est = sd.view(S, 2, 500, 3).mean((1, 2, 3))
    assert abs(est[0] - 0.05) < 0.02 and abs(est[1] - 0.2) < 0.04


def test_ensemble_members_see_different_bootstraps():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    o, a = torch.randn(1, 200, 2), torch.rand(1, 200, 1)
    m = Dynamics(1, 3, 2, 1, probabilistic=False, hidden=(16,))
    m.fit(o, a, o + a, 50, gen=g)
    w = m.net[0].w.detach()
    assert not torch.allclose(w[0], w[1]) and not torch.allclose(w[1], w[2])


def test_cem_with_true_model_balances_the_pendulum():
    torch.manual_seed(0)
    cem = CEM("Pendulum", 1, None, "cpu", H=15, P=64, K=8, iters=3)
    env = Pendulum(1, "cpu", 0)
    env.state = torch.tensor([[0.3, 0.0]])
    o, total = env.obs(), 0.0
    g = torch.Generator().manual_seed(0)
    for _ in range(60):
        o, r, _, _ = env.step(cem.act(o, g)[:, :1])
        total += r.item()
    assert abs(env.state[0, 0].item()) < 0.1 and total > -10


def test_training_loop_and_compounding_run(monkeypatch):
    monkeypatch.setitem(planner.PLAN, "Pendulum", dict(H=5, P=16, K=4, iters=2))
    out, data, model = run("Pendulum", "PE", 2, S=1, log=lambda m: None)
    assert len(out["returns"]) == 2 and data[0].shape == (1, 400, 3)
    res = compounding("Pendulum", data, 1, "cpu", H=5, holdout=1, log=lambda m: None, quick=True)
    assert all(len(res[k]["error"]) == 5 and all(math.isfinite(e) for e in res[k]["error"]) for k in res)
