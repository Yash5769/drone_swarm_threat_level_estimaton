from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from gym_env import DroneSwarmEnv

VECNORM_PATH = "vecnormalize.pkl"


class EntropyAnnealCallback(BaseCallback):
    """
    At 100k timesteps, entropy_loss barely moved across the entire
    run (-3.73 -> -3.49) with a fixed ent_coef=0.01 -- the policy
    stayed close to its initial exploration level right through to
    the end instead of sharpening into a confident, specialized
    choice. Linearly anneal ent_coef from start_coef down to
    end_coef over the course of training: explore broadly early,
    commit late. model.ent_coef is read fresh at the top of every
    PPO.train() call, so mutating it here takes effect immediately
    on the next policy update.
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


def train(total_timesteps=500_000, num_effectors=3):
    env = make_vec_env(lambda: DroneSwarmEnv(num_effectors), n_envs=4)
    # FIX (Section 5.4 finding): observation vector mixes positions
    # (-200..200), velocities (-5..5), and binary/small-range fields
    # (alive, swarm_id, cooldown) on very different scales with no
    # normalization. SB3's default MlpPolicy applies none internally,
    # so unnormalized obs starve the network of useful gradient signal
    # on the small-scale features. VecNormalize tracks a running
    # mean/variance per observation dimension and standardizes before
    # the policy ever sees it. Reward is left unnormalized (norm_reward
    # =False) so ep_rew_mean stays directly comparable to the raw
    # -10/+5/-1 reward function described in Section 7.2.
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env = make_vec_env(lambda: DroneSwarmEnv(num_effectors), n_envs=1)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False  # eval env must not update running stats itself

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )
    ent_cb = EntropyAnnealCallback(start_coef=0.01, end_coef=0.001)

    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,          # larger rollout buffer for the longer run
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,         # starting value; annealed down by ent_cb
        # Bigger network: default MlpPolicy is [64,64]/[64,64]. A
        # 393-dim observation -> 42-way discrete decision is a harder
        # mapping to learn than the original (smaller) config assumed;
        # giving the policy/value nets more capacity.
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
    )

    print(f"Training PPO | effectors={num_effectors} | timesteps={total_timesteps:,} "
          f"| net_arch=[128,128] | ent_coef anneal 0.01->0.001")
    model.learn(total_timesteps=total_timesteps, callback=[eval_cb, ent_cb])
    model.save("ppo_drone_swarm")
    env.save(VECNORM_PATH)   # persist running obs mean/variance for eval-time reuse
    print(f"Done. Saved: ppo_drone_swarm.zip + {VECNORM_PATH}")

    # Auto-evaluate after training
    from evaluate_rl import evaluate
    evaluate(episodes=20)

    return model


if __name__ == "__main__":
    train()
