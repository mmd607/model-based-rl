# Model-based RL: planning with learned models vs model-free SAC

Model-based RL learns how the world works and then plans in its head. Model-free RL learns a policy
directly from reward. This repository builds both from scratch in PyTorch on batched simulators, using
no gym and no RL libraries, and asks three questions:

1. **How much experience does each need?** CEM model-predictive control (planning with a learned
   dynamics model, as in PETS) against SAC.
2. **Which model?** All of these plan with the same CEM planner:
   * a single deterministic network (D);
   * a bootstrap ensemble of deterministic networks (DE);
   * a probabilistic ensemble (PE, PETS: Chua et al. 2018);
   * the true simulator, as an upper bound.
3. **How fast does model error compound** over the planning horizon, and does the ensemble's
   disagreement know how wrong it is?

![benchmark](docs/benchmark.png)

## Setup

* **Pendulum swing-up:** the classic torque-limited dynamics, 200-step episodes. The motor is too weak to
  lift the pendulum directly, so the agent must swing it back and forth. The optimum is computed by dynamic
  programming in the sibling repository [continuous-control-rl](https://github.com/mmd607/continuous-control-rl):
  −141 on average over 1,000 start states.
* **Cart-pole swing-up:** a pole hanging below a cart with walls; 250-step episodes; no reference solution.
* **Planner:** CEM with 400 action sequences, horizon 25 (pendulum) or 30 (cart-pole), the top 40 kept,
  5 iterations and a warm start.
  * Ensembles use 5 members and TS-∞ propagation: member k always carries particle k.
  * Rewards are computed from the known reward function. Only the dynamics are learned.
* **Models:** 3×200 SiLU MLPs predicting the normalised change in the observation. They are retrained
  after every episode on all data so far.
* **Runs:** 5 seeds of every agent run in one batched process on a laptop RTX 4050.
  * Model-based agents: 15 episodes (pendulum) or 30 (cart-pole).
  * SAC: 30,000 or 150,000 steps.

## Results (`docs/results.json`; mean of 5 seeds)

### Experience needed

Environment steps per seed until the mean episode return first reaches a threshold:

| | pendulum (return ≥ −200) | cart-pole (return ≥ 220) |
|---|---|---|
| MPC with the true simulator | 600 | 500 |
| MPC + single deterministic model (D) | 1,000 | 2,500 |
| MPC + deterministic ensemble (DE) | 1,000 | **2,250** |
| MPC + probabilistic ensemble (PETS) | 1,600 | 3,000 |
| SAC (model-free) | 6,000 | 30,000 |

* **Planning with a learned model needs 6–13× less experience than SAC.**
* After that, everyone converges to the same place:
  * Cart-pole, mean of the last 5 episodes: true model 228.1, PE 228.6, DE 228.3, D 227.8. SAC finishes
    at 229.3.
  * Pendulum: from episode 8 on, all four planners return the same episode returns to within 2 units.
* **The planner, not the model, limits the final pendulum score.** With the true simulator, the planner
  averages −172 over the last 5 episodes. That is one episode per seed from random starts, so it is
  noisy; the dynamic-programming optimum is −141. Learned models match the true simulator almost exactly
  (D −171.6, DE −172.3, PE −172.9). SAC, evaluated on many starts, finishes at −149.
* **Compute is the price.** Choosing each action simulates 50,000–60,000 model steps (400 sequences
  × 5 iterations × horizon 25–30).
  * Cart-pole MPC with the true simulator took 104 minutes for 30 episodes; the learned models took 19–26
    minutes.
  * SAC finished 150,000 steps in 44 minutes.
  * The bottom row of the figure plots return against wall-clock time.

### Model error compounds

Open-loop prediction error, from held-out cart-pole episodes, in units of each observation's standard deviation:

| steps ahead | 1 | 10 | 30 |
|---|---|---|---|
| single deterministic model | 0.0045 | 0.050 | 1.03 |
| deterministic ensemble (mean) | 0.0020 | 0.019 | 0.53 |
| probabilistic ensemble (mean) | **0.0013** | **0.010** | **0.37** |

* The error grows roughly exponentially with the horizon: 230–290× from 1 to 30 steps.
* Averaging an ensemble halves it, and probabilistic members trained with NLL halve it again.
* **The best model did not make the best agent.** PETS had the most accurate model but was the slowest
  learner on cart-pole (episodes 2–10, panel b).
  * One plausible cause: the Gaussian NLL down-weights high-variance transitions early, when data is
    scarce.
  * The ranking reverses once all models are accurate enough. This is one benchmark, not a general
    finding.

### Ensemble calibration (panel f)

The spread of the ensemble's predictions is **2.1–2.7× larger than its actual error** (PE 2.45 at 1 step,
2.72 at 20, 1.99 at 30). The ensembles are *under-confident* here. The disagreement points in the right
direction (spread grows with the horizon, like the error), but its scale should not be read as an error bar.

## Honest caveats

* Two low-dimensional tasks with smooth, noise-free dynamics: the favourable case for model-based RL.
  PETS's advantages on stochastic dynamics (the aleatoric part) are not tested here.
* One episode per seed per data point for the planners. The pendulum curves move with the start states,
  which are shared across agents, so the agents' curves rise and fall together.
* One seed of the single-model planner dropped to 17.6 at cart-pole episode 20, then recovered. The
  ensembles never did that.
* SAC uses one hyper-parameter setting from the sibling repo. Its sample efficiency could be improved,
  for example with a higher update-to-data ratio (as in MBPO/REDQ), and that is the standard rebuttal to
  numbers like these.
* The GPU was shared with other benchmarks during part of the run, so the wall-clock numbers are
  approximate.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                    # 6 tests
python -m mbrl benchmark                     # pendulum (~35 min) + cart-pole (~4 h) on a laptop GPU
python -m mbrl benchmark --quick             # smoke test
python -m mbrl benchmark --only pendulum     # re-run one stage, merged into docs/results.json
```

The tests cover:
* the planner's reward equals the environment's reward;
* the true model equals the environment;
* the probabilistic model learns both the noise level and the dynamics;
* ensemble members see different bootstrap samples;
* CEM with the true model balances the pendulum;
* the training loop and the compounding measurement run end to end.

## Layout

```
src/mbrl/
  envs.py         batched pendulum and cart-pole simulators (shared with continuous-control-rl)
  tasks.py        reward functions and the true step for planning
  models.py       D / DE / PE dynamics models, batched over seeds and ensemble members
  planner.py      CEM model-predictive control (TS-infinity), the model-based training loop
  sac.py          seed-batched SAC baseline
  experiments.py  stages: pendulum, cartpole (+ compounding error and calibration)
  cli.py          `python -m mbrl benchmark`, figure
```

## References

* K. Chua, R. Calandra, R. McAllister, S. Levine (2018), *Deep RL in a handful of trials using probabilistic dynamics models* (PETS).
* A. Nagabandi et al. (2018), *Neural network dynamics for model-based deep RL with model-free fine-tuning*.
* M. Janner, J. Fu, M. Zhang, S. Levine (2019), *When to trust your model: model-based policy optimization* (MBPO).
* T. Haarnoja et al. (2018), *Soft actor-critic*.

MIT license.
