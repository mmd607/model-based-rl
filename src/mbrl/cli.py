"""`python -m mbrl benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

COL = {"true model": "#111827", "PE": "#2563eb", "DE": "#16a34a", "D": "#dc2626", "SAC": "#ea580c"}
LABEL = {"true model": "MPC, true simulator", "PE": "PETS: probabilistic ensemble", "DE": "deterministic ensemble",
         "D": "single deterministic model", "SAC": "SAC (model-free)"}
DP_PENDULUM = -140.98      # dynamic-programming optimum on the same 1,000 start states (continuous-control-rl)


def _curves(ax, runs, key):
    for name, r in runs.items():
        if name == "SAC":
            x = np.array([p[key] for p in r["curve"]])
            y = np.array([p["ret"] for p in r["curve"]])
        else:
            x = np.array(r["steps"] if key == "step" else r["times"])
            y = np.array(r["returns"])
        ax.plot(x, y.mean(1), "o-" if name != "SAC" else "-", ms=3, color=COL[name], label=LABEL[name], lw=1.6)
        ax.fill_between(x, y.min(1), y.max(1), color=COL[name], alpha=0.15, lw=0)


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    for col, (stage, title) in enumerate([("pendulum", "Pendulum swing-up"), ("cartpole", "Cart-pole swing-up")]):
        if stage not in res:
            continue
        ax = axs[0, col]
        _curves(ax, res[stage]["runs"], "step")
        if stage == "pendulum":
            ax.axhline(DP_PENDULUM, color="k", ls=":", lw=1, label="dynamic-programming optimum")
            ax.set_ylim(-1600, -50)
        ax.set(xscale="log", xlabel="environment steps per seed", ylabel="episode return",
               title=f"({'ab'[col]}) {title}: return vs experience")
        ax.legend(fontsize=8, loc="lower right")
        ax = axs[1, col]
        _curves(ax, res[stage]["runs"], "seconds")
        if stage == "pendulum":
            ax.set_ylim(-1600, -50)
        ax.set(xscale="log", xlabel="wall-clock seconds (5 seeds together, RTX 4050)", ylabel="episode return",
               title=f"({'de'[col]}) {title}: return vs compute")
    if "cartpole" in res and "compounding" in res["cartpole"]:
        cp = res["cartpole"]["compounding"]
        ax = axs[0, 2]
        for name in ["D", "DE", "PE"]:
            e = np.array(cp[name]["error"])
            ax.plot(np.arange(1, len(e) + 1), e, color=COL[name], label=LABEL[name], lw=1.8)
        ax.set(yscale="log", xlabel="steps predicted ahead (open loop)", ylabel="prediction error (RMS, in data std units)",
               title="(c) Cart-pole: model error compounds over the horizon")
        ax.legend(fontsize=8)
        ax = axs[1, 2]
        for name in ["DE", "PE"]:
            e, s = np.array(cp[name]["error"]), np.array(cp[name]["spread"])
            ax.plot(np.arange(1, len(e) + 1), s / e, color=COL[name], label=LABEL[name], lw=1.8)
        ax.axhline(1, color="k", lw=0.8)
        ax.set(xlabel="steps predicted ahead", ylabel="ensemble spread / actual error",
               title="(f) Ensemble spread / actual error\n(1 = calibrated, above 1 = under-confident)")
        ax.legend(fontsize=8)
    fig.suptitle("Model-based RL (CEM planning with learned models) vs model-free SAC "
                 f"(mean of {res['config']['seeds']} seeds, band = min–max)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mbrl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    a = ap.parse_args(argv)
    res = run(quick=a.quick, only=a.only)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):
        old = json.load(open(path))
        old.setdefault("seconds", {}).update(res["seconds"])
        for k in res:
            if k not in ("config", "seconds", "total_seconds"):
                old[k] = res[k]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(path, "w") as f:
        json.dump(res, f)
    plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")
    return 0
