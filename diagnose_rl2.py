"""
diagnose_rl2.py
----------------
Calls the ACTUAL run_rl_episode()/load_vecnorm_stats() functions from
evaluate_rl.py directly (not a hand-rolled copy), to see whether the
bug is in that function specifically vs. the general approach.
"""
from stable_baselines3 import PPO
from evaluate_rl import run_rl_episode, load_vecnorm_stats, compute_metrics, VECNORM_PATH

model = PPO.load("ppo_drone_swarm")
vecnorm = load_vecnorm_stats(VECNORM_PATH)

for i in range(3):
    env = run_rl_episode(model, vecnorm=vecnorm)
    print(f"\nEpisode {i+1}:")
    print("  type(env):", type(env))
    print("  total_shots:", env.total_shots, " hits:", env.hits,
          " damage:", env.damage, " time_step:", env.time_step)
    print("  alive drones:", sum(d.alive for d in env.drones))
    m = compute_metrics(env)
    print("  compute_metrics ->", {k: v for k, v in m.items() if k != "per_swarm"})
