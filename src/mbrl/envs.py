"""Batched physics environments in PyTorch.

Every environment simulates n copies at once on one device. Actions are in [-1, 1]^A and scaled inside the
environment. `step` returns the next observation *before* any reset, the reward, `terminated` (a terminal state: only LQR has
one) and `truncated` (the time limit). Call `reset_where(mask)` afterwards to restart finished copies.

    LQR        a 2-D point mass (double integrator), quadratic cost: the optimum is known exactly (Riccati). Leaving
               the box |x_i| <= 4 ends the episode with a cost of 1,000, more than the optimal cost-to-go from any
               state in the box (64 * lambda_max(P_0) = 978), so the optimum is unchanged (the optimal controller
               never goes past 1.15); it only keeps exploring agents from accumulating astronomically large costs.
    Pendulum   torque-limited swing-up (the classic benchmark dynamics): too weak to lift the pendulum directly, so
               it must swing back and forth; the optimum is computed by dynamic programming in reference.py
    CartPole   swing-up of a pole on a cart with walls; no reference solution
"""
from __future__ import annotations

import math

import torch


class Env:
    obs_dim: int
    act_dim: int
    horizon: int

    def __init__(self, n, device="cpu", seed=0):
        self.n, self.device = n, torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.t = torch.zeros(n, dtype=torch.long, device=self.device)
        self.state = self.sample_init(n)

    def _u(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def reset(self):
        self.state = self.sample_init(self.n)
        self.t.zero_()
        return self.obs()

    def reset_where(self, mask):
        if mask.any():
            k = int(mask.sum())
            self.state[mask] = self.sample_init(k)
            self.t[mask] = 0
        return self.obs()

    def step(self, a):
        a = a.clamp(-1, 1)
        r = self.dynamics(a)
        self.t += 1
        truncated = self.t >= self.horizon
        terminated = self.terminal()
        if terminated.any():
            r = r - self.penalty * terminated.float()
        return self.obs(), r, terminated, truncated & ~terminated

    penalty = 0.0

    def terminal(self):
        return torch.zeros(self.n, dtype=torch.bool, device=self.device)


class LQR(Env):
    """x = (p_x, p_y, v_x, v_y); p' = p + dt v, v' = v + dt u; cost x'Qx + u'Ru with Q = I, R = 0.1 I; u = 5 a."""
    obs_dim, act_dim, horizon = 4, 2, 200
    dt, u_max, r_weight, box, penalty = 0.1, 5.0, 0.1, 4.0, 1000.0

    def terminal(self):
        return (self.state.abs() > self.box).any(-1)

    @staticmethod
    def matrices():
        dt = LQR.dt
        A = torch.eye(4, dtype=torch.float64)
        A[0, 2] = A[1, 3] = dt
        B = torch.zeros(4, 2, dtype=torch.float64)
        B[2, 0] = B[3, 1] = dt
        return A, B, torch.eye(4, dtype=torch.float64), LQR.r_weight * torch.eye(2, dtype=torch.float64)

    def sample_init(self, k):
        return self._u(k, 4) * 2 - 1                               # uniform on [-1, 1]^4

    def obs(self):
        return self.state.clone()

    def dynamics(self, a):
        u = a * self.u_max
        x = self.state
        cost = (x * x).sum(-1) + self.r_weight * (u * u).sum(-1)
        p, v = x[:, :2], x[:, 2:]
        self.state = torch.cat([p + self.dt * v, v + self.dt * u], -1)
        return -cost


def angle_normalize(th):
    return torch.remainder(th + math.pi, 2 * math.pi) - math.pi


class Pendulum(Env):
    """theta = 0 is upright. Torque |u| <= 2, dt = 0.05, 200 steps, reward -(theta^2 + 0.1 thetadot^2 + 0.001 u^2)."""
    obs_dim, act_dim, horizon = 3, 1, 200
    g, m, l, dt, max_speed, max_torque = 10.0, 1.0, 1.0, 0.05, 8.0, 2.0

    def sample_init(self, k):
        th = (self._u(k) * 2 - 1) * math.pi
        thd = self._u(k) * 2 - 1
        return torch.stack([th, thd], -1)

    def obs(self):
        th, thd = self.state[:, 0], self.state[:, 1]
        return torch.stack([torch.cos(th), torch.sin(th), thd], -1)

    @classmethod
    def transition(cls, th, thd, u):
        """Shared by the environment and the dynamic-programming reference."""
        r = -(angle_normalize(th) ** 2 + 0.1 * thd ** 2 + 0.001 * u ** 2)
        thd2 = (thd + (3 * cls.g / (2 * cls.l) * torch.sin(th) + 3.0 / (cls.m * cls.l ** 2) * u) * cls.dt)
        thd2 = thd2.clamp(-cls.max_speed, cls.max_speed)
        th2 = th + thd2 * cls.dt
        return th2, thd2, r

    def dynamics(self, a):
        u = a[:, 0] * self.max_torque
        th2, thd2, r = self.transition(self.state[:, 0], self.state[:, 1], u)
        self.state = torch.stack([angle_normalize(th2), thd2], -1)
        return r


class CartPole(Env):
    """Swing-up: the pole starts hanging down (theta = pi) and must be balanced upright, cart near the centre.

    Classic cart-pole physics (cart 1 kg, pole 0.1 kg, half-length 0.5 m), force |F| <= 10 N, control step 0.05 s
    integrated in 5 semi-implicit Euler substeps, walls at |x| = 2.4 that stop the cart. 250 steps (12.5 s).
    Reward in [0, 1] per step: (1 + cos theta) / 2, times (1 - x^2 / 2.4^2 / 2) for staying central, minus 0.001 a^2.
    """
    obs_dim, act_dim, horizon = 5, 1, 250
    g, mc, mp, l, f_max, dt, sub, wall = 9.8, 1.0, 0.1, 0.5, 10.0, 0.05, 5, 2.4

    def sample_init(self, k):
        n = (self._u(k, 4) * 2 - 1) * 0.05
        return torch.stack([n[:, 0], n[:, 1], math.pi + n[:, 2], n[:, 3]], -1)

    def obs(self):
        x, xd, th, thd = self.state.unbind(-1)
        return torch.stack([x, xd, torch.cos(th), torch.sin(th), thd], -1)

    def dynamics(self, a):
        F = a[:, 0] * self.f_max
        x, xd, th, thd = self.state.unbind(-1)
        h = self.dt / self.sub
        M = self.mc + self.mp
        for _ in range(self.sub):
            s, c = torch.sin(th), torch.cos(th)
            tmp = (F + self.mp * self.l * thd ** 2 * s) / M
            thdd = (self.g * s - c * tmp) / (self.l * (4.0 / 3.0 - self.mp * c ** 2 / M))
            xdd = tmp - self.mp * self.l * thdd * c / M
            xd = xd + h * xdd
            x = x + h * xd
            thd = thd + h * thdd
            th = th + h * thd
            hit = x.abs() > self.wall
            x = x.clamp(-self.wall, self.wall)
            xd = torch.where(hit, torch.zeros_like(xd), xd)
        self.state = torch.stack([x, xd, angle_normalize(th), thd], -1)
        upright = (1 + torch.cos(th)) / 2
        centred = 1 - (x / self.wall) ** 2 / 2
        return upright * centred - 0.001 * a[:, 0] ** 2


ENVS = {"LQR": LQR, "Pendulum": Pendulum, "CartPole": CartPole}
