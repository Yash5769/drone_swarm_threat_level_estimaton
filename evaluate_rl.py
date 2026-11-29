"""
evaluate_rl.py
--------------
Compares trained MaskablePPO models with a random baseline and the four
rule-based strategies.

Every method faces the same attacks (same random seeds), so differences are
measured pairwise, with 95% confidence intervals.

  python evaluate_rl.py                       (the model saved by train_rl.py)
  python evaluate_rl.py --models a b c        (several training runs; each
                                               folder holds model.zip and
                                               vecnormalize.pkl)
"""
import argparse
import csv
import os

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gym_env import DroneSwarmEnv, observe, action_mask
from environment import (Environment,
                         STRATEGY_CLOSEST, STRATEGY_FASTEST,
                         STRATEGY_THREAT,  STRATEGY_PREDICTED)

HERE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "masked", "seed0")

# Far from the seeds used for training
FIRST_EVAL_SEED = 1_000_000


# ──────────────────────────────────────────────────────────────
# Policies: each is a function (env, effector) -> drone
# ──────────────────────────────────────────────────────────────
def load_policy(model_dir=MODEL_DIR):
    """Trained MaskablePPO model as a target chooser."""
    model_path = os.path.join(model_dir, "model.zip")
    stats_path = os.path.join(model_dir, "vecnormalize.pkl")
    for path in (model_path, stats_path):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found; run train_rl.py first.")

    torch.set_num_threads(1)     # tiny network: extra threads only slow it
    model   = MaskablePPO.load(model_path, device="cpu")
    # Only the saved observation mean/variance is needed, not a live VecEnv
    vecnorm = VecNormalize.load(stats_path, DummyVecEnv([DroneSwarmEnv]))
    vecnorm.training = False

    def choose(env, effector):
        obs = vecnorm.normalize_obs(observe(env, effector))
        action, _ = model.predict(obs, action_masks=action_mask(env, effector),
                                  deterministic=True)
        return env.drones[int(action)]

    return choose


def random_policy(seed):
    """Uniformly random choice among the valid targets."""
    rng = np.random.default_rng(seed)

    def choose(env, effector):
        candidates = env.targets_in_range(effector)
        return candidates[rng.integers(len(candidates))]

    return choose


# ──────────────────────────────────────────────────────────────
# Episodes
# ──────────────────────────────────────────────────────────────
def run_episode(seed, strategy=STRATEGY_THREAT, chooser=None, num_effectors=3):
    np.random.seed(seed)
    env = Environment(num_effectors=num_effectors, strategy=strategy)
    while not env.is_done() and env.time_step < 300:
        env.step(chooser=chooser)
    return env


def compute_metrics(env):
    metrics = env.get_accuracy()
    per_swarm = {}
    for sid, label in env.swarm_labels.items():
        drones      = [d for d in env.drones if d.swarm_id == sid]
        intercepted = sum(1 for d in drones if not d.alive
                          and d.distance_to_target() >= 1.5)
        per_swarm[label] = 100.0 * intercepted / len(drones)
    return {**metrics, "per_swarm": per_swarm}


def ci95(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan")
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values))


# ──────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────
def evaluate(model_dirs=(MODEL_DIR,), episodes=500, output=None):
    seeds = range(FIRST_EVAL_SEED, FIRST_EVAL_SEED + episodes)

    def play(make_chooser=lambda seed: None, strategy=STRATEGY_THREAT):
        return [compute_metrics(run_episode(s, strategy, make_chooser(s)))
                for s in seeds]

    results = {"Random": play(random_policy)}
    for name, strategy in [("Closest",   STRATEGY_CLOSEST),
                           ("Fastest",   STRATEGY_FASTEST),
                           ("Threat",    STRATEGY_THREAT),
                           ("Predicted", STRATEGY_PREDICTED)]:
        results[name] = play(strategy=strategy)
    for model_dir in model_dirs:
        policy = load_policy(model_dir)
        name = "RL" if len(model_dirs) == 1 else \
            f"RL {os.path.basename(os.path.normpath(model_dir))}"
        results[name] = play(lambda seed: policy)

    rate   = lambda name: np.array([m["interception_rate"] for m in results[name]])
    swarms = list(results["Random"][0]["per_swarm"])
    rows   = []
    for name, episodes_metrics in results.items():
        gap = rate(name) - rate("Random")
        rows.append({
            "method"              : name,
            "interception_rate"   : round(rate(name).mean(), 3),
            "ci95"                : round(ci95(rate(name)), 3),
            "minus_random"        : round(gap.mean(), 3),
            "minus_random_ci95"   : round(ci95(gap), 3),
            "avg_damage"          : round(np.mean(
                [m["damage_taken"] for m in episodes_metrics]), 3),
            **{s: round(np.mean(
                [m["per_swarm"][s] for m in episodes_metrics]), 2) for s in swarms},
        })

    print(f"\n{episodes} attacks per method, identical across methods\n")
    print(f"  {'Method':<14}{'Intercept %':>16}{'vs Random (paired)':>24}{'Damage':>9}")
    for r in rows:
        print(f"  {r['method']:<14}"
              f"{r['interception_rate']:>9.2f} ±{r['ci95']:<5.2f}"
              f"{r['minus_random']:>+14.2f} ±{r['minus_random_ci95']:<5.2f}"
              f"{r['avg_damage']:>11.2f}")

    print("\n  Interception % by swarm")
    print(f"  {'Method':<14}" + "".join(f"{s:>10}" for s in swarms))
    for r in rows:
        print(f"  {r['method']:<14}" + "".join(f"{r[s]:>10.1f}" for s in swarms))

    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Saved: {output}")

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare targeting methods.")
    parser.add_argument("--models", nargs="+", default=[MODEL_DIR],
                        help="folders containing model.zip and vecnormalize.pkl")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--output",
                        default=os.path.join(HERE, "results", "evaluation.csv"))
    args = parser.parse_args()
    evaluate(args.models, args.episodes, args.output)
