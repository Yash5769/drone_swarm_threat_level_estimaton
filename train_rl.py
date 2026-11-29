"""
train_rl.py — train a MaskablePPO agent to choose targets.

  python train_rl.py                          one run, saved to models/masked/seed0/
  python train_rl.py --seed 1 --out <folder>  another independent run
"""
import argparse
import os

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from gym_env import DroneSwarmEnv
from evaluate_rl import MODEL_DIR, evaluate


class EntropyAnnealCallback(BaseCallback):
    """
    Linearly anneal ent_coef from start_coef down to end_coef over the
    course of training: explore broadly early, commit late. model.ent_coef
    is read fresh at the top of every train() call, so mutating it here
    takes effect on the next policy update.
    """
    def __init__(self, start_coef=0.01, end_coef=0.001, verbose=0):
        super().__init__(verbose)
        self.start_coef = start_coef
        self.end_coef   = end_coef

    def _on_step(self):
        total = getattr(self.model, "_total_timesteps", None) or 1
        progress = min(1.0, self.num_timesteps / total)
        self.model.ent_coef = self.start_coef + (self.end_coef - self.start_coef) * progress
        return True


def train(total_timesteps=500_000, num_effectors=3, seed=0, out=MODEL_DIR,
          verbose=1):
    env = make_vec_env(lambda: DroneSwarmEnv(num_effectors), n_envs=4, seed=seed)
    # Observations mix positions, velocities and 0/1 flags on very different
    # scales, so standardise them. Rewards stay raw to remain comparable.
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    model = MaskablePPO(
        "MlpPolicy", env,
        verbose=verbose,
        seed=seed,
        device="cpu",
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,         # starting value; annealed down by the callback
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
    )

    print(f"Training MaskablePPO | seed={seed} | decisions={total_timesteps:,}")
    model.learn(total_timesteps=total_timesteps,
                callback=EntropyAnnealCallback(0.01, 0.001))

    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, "model.zip"))
    env.save(os.path.join(out, "vecnormalize.pkl"))
    print(f"Done. Saved model.zip and vecnormalize.pkl in {out}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the targeting agent.")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=MODEL_DIR)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--threads", type=int, default=2,
                        help="CPU threads for the neural network")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    train(args.timesteps, seed=args.seed, out=args.out,
          verbose=0 if args.quiet else 1)

    if not args.no_eval:
        evaluate([args.out], output=os.path.join(args.out, "evaluation.csv"))
