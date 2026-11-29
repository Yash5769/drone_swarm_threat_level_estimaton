"""
diagnose_rl.py
--------------
One-off diagnostic: step a single RL episode by hand and print exactly
what's happening at each stage, to find why evaluate_rl.py's RL arm is
showing 0 shots / 0 damage over a full episode while the heuristics
(same Environment/drone code) behave normally.
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gym_env import DroneSwarmEnv

model = PPO.load("ppo_drone_swarm")
print("Policy observation_space:", model.observation_space)
print("Policy action_space     :", model.action_space)

dummy = DummyVecEnv([lambda: DroneSwarmEnv()])
vecnorm = VecNormalize.load("vecnormalize.pkl", dummy)
vecnorm.training = False
vecnorm.norm_reward = False
print("VecNormalize obs_rms.mean shape:", vecnorm.obs_rms.mean.shape)
print("VecNormalize clip_obs:", vecnorm.clip_obs)

env = DroneSwarmEnv(num_effectors=3)
obs, info = env.reset()
print("\nraw obs shape/dtype:", obs.shape, obs.dtype)

norm_obs = vecnorm.normalize_obs(obs)
print("normalized obs shape/dtype:", norm_obs.shape, norm_obs.dtype,
      "min/max:", norm_obs.min(), norm_obs.max())

action, _ = model.predict(norm_obs, deterministic=True)
print("\naction from model.predict:", action, type(action),
      getattr(action, "shape", None), getattr(action, "dtype", None))
print("int(action):", int(action))

print("\nEnvironment before any step:")
print("  num_drones   :", env.env.num_drones)
print("  alive drones :", sum(d.alive for d in env.env.drones))
print("  total_shots  :", env.env.total_shots)
print("  damage       :", env.env.damage)
print("  effectors    :", len(env.env.effectors),
      "ranges:", [e.range for e in env.env.effectors],
      "cooldowns:", [e.current_cooldown for e in env.env.effectors])

print("\n--- stepping 15 times manually ---")
for i in range(15):
    action, _ = model.predict(norm_obs, deterministic=True)
    a_int = int(action)
    obs, reward, terminated, truncated, info = env.step(a_int)
    norm_obs = vecnorm.normalize_obs(obs)
    alive = sum(d.alive for d in env.env.drones)
    print(f"step {i+1:2d}: action={a_int:3d}  reward={reward:+6.1f}  "
          f"shots={env.env.total_shots:3d}  hits={env.env.hits:3d}  "
          f"damage={env.env.damage:3d}  alive={alive:3d}  "
          f"terminated={terminated}  truncated={truncated}")
    if terminated or truncated:
        print("EPISODE ENDED at step", i + 1)
        break

print("\nFinal env.env state after loop:")
print("  total_shots:", env.env.total_shots, " hits:", env.env.hits,
      " damage:", env.env.damage, " time_step:", env.env.time_step)
