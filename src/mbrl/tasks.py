"""What the planner is given about each task: the reward as a function of (observation, action, next observation),
and, for the "true model" upper bound, the simulator itself driven from observations."""
from __future__ import annotations

import torch

from .envs import ENVS, CartPole, Pendulum


def reward(env_name, o, a, o2):
    a = a.clamp(-1, 1)
    if env_name == "Pendulum":
        th = torch.atan2(o[..., 1], o[..., 0])
        u = a[..., 0] * Pendulum.max_torque
        return -(th ** 2 + 0.1 * o[..., 2] ** 2 + 0.001 * u ** 2)
    if env_name == "CartPole":
        x, c = o2[..., 0], o2[..., 2]
        return (1 + c) / 2 * (1 - (x / CartPole.wall) ** 2 / 2) - 0.001 * a[..., 0] ** 2
    raise ValueError(env_name)


def to_state(env_name, o):
    if env_name == "Pendulum":
        return torch.stack([torch.atan2(o[..., 1], o[..., 0]), o[..., 2]], -1)
    if env_name == "CartPole":
        return torch.stack([o[..., 0], o[..., 1], torch.atan2(o[..., 3], o[..., 2]), o[..., 4]], -1)
    raise ValueError(env_name)


@torch.no_grad()
def true_step(env_name, o, a):
    """The real simulator as a 'model': any leading shape."""
    shape = o.shape[:-1]
    E = ENVS[env_name]
    n = int(torch.tensor(shape).prod()) if len(shape) else 1
    env = E.__new__(E)                      # skip __init__ (no random initial states needed)
    env.n, env.device = n, o.device
    env.state = to_state(env_name, o).reshape(n, -1)
    env.dynamics(a.reshape(n, -1).clamp(-1, 1))
    return env.obs().reshape(*shape, -1)
