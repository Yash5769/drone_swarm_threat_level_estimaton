"""
airsim_bridge.py — show the drone swarm simulation inside AirSim.

The Python Environment stays in charge of movement and interception.
AirSim only displays it: vehicle models are teleported to the simulated
positions, and coloured markers show swarm membership and shots.

Usage:
  1. python airsim_bridge.py --write-settings
  2. Start the simulator with the printed command.
  3. python airsim_bridge.py                  (rule-based targeting)
     python airsim_bridge.py --policy rl      (trained PPO model)
"""
import argparse
import json
import os
import time

import numpy as np

from environment import (Environment,
                         STRATEGY_CLOSEST, STRATEGY_FASTEST,
                         STRATEGY_THREAT,  STRATEGY_PREDICTED)

HERE          = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(HERE, "airsim_settings.json")
SIM_EXE       = os.path.join(os.path.expanduser("~"), "Downloads", "AirSimNH",
                             "AirSimNH", "WindowsNoEditor", "AirSimNH.exe")

NUM_EFFECTORS = 3
MAX_STEPS     = 300          # same episode limit as DroneSwarmEnv

# NED height (negative = up) where destroyed drones are parked, out of sight
PARKED_Z = 500.0

# Darker than the matplotlib colours: Unreal's exposure washes out bright ones
COLORS = {
    "royalblue" : [0.00, 0.00, 0.60, 1.0],
    "darkorange": [0.60, 0.15, 0.00, 1.0],
    "purple"    : [0.25, 0.00, 0.40, 1.0],
    "crimson"   : [0.50, 0.00, 0.00, 1.0],
    "teal"      : [0.00, 0.25, 0.15, 1.0],
}
WHITE  = [1.0, 1.0, 1.0, 1.0]
GREEN  = [0.0, 1.0, 0.0, 1.0]
ORANGE = [1.0, 0.5, 0.0, 1.0]
RED    = [1.0, 0.0, 0.0, 1.0]
YELLOW = [1.0, 1.0, 0.0, 1.0]


# ──────────────────────────────────────────────────────────────
# Coordinates
# ──────────────────────────────────────────────────────────────
def to_ned(position, lift):
    """
    Simulation (x, y, z-up) -> AirSim NED (z-down). 1 unit = 1 metre.
    `lift` raises the whole scene so low drones clear the ground.
    """
    return np.array([position[0], position[1], -(position[2] + lift)], dtype=float)


# ──────────────────────────────────────────────────────────────
# Vehicle layout — shared by the settings file and the bridge
# ──────────────────────────────────────────────────────────────
def pick_drone_ids(drones, count):
    """Choose which drones get a 3D model, taking turns between swarms."""
    by_swarm = {}
    for d in drones:
        by_swarm.setdefault(d.swarm_id, []).append(d.id)

    queues, chosen = list(by_swarm.values()), []
    depth = 0
    while len(chosen) < min(count, len(drones)):
        for q in queues:
            if depth < len(q) and len(chosen) < count:
                chosen.append(q[depth])
        depth += 1
    return chosen


def defender_spawns(env, lift):
    return {f"Defender{e.id}": to_ned(e.position, lift) for e in env.effectors}


def hostile_spawns(count):
    """Start positions in a grid ahead of the defenders; moved on frame one."""
    return {
        f"Hostile{i:02d}": np.array([30.0 + 3.0 * (i // 7),
                                     3.0 * (i % 7) - 9.0,
                                     -20.0])
        for i in range(count)
    }


def build_settings(num_vehicles, lift):
    env    = Environment(num_effectors=NUM_EFFECTORS)
    spawns = defender_spawns(env, lift)          # first vehicle = camera anchor
    spawns.update(hostile_spawns(min(num_vehicles, env.num_drones)))

    return {
        "SettingsVersion": 1.2,
        "SimMode": "Multirotor",
        # No flight dynamics: vehicles stay exactly where the bridge puts them
        "PhysicsEngineName": "ExternalPhysicsEngine",
        "ViewMode": "SpringArmChase",
        "CameraDirector": {"FollowDistance": -3, "X": -45, "Y": 0, "Z": -30,
                           "Pitch": -25, "Roll": 0, "Yaw": 0},
        "Vehicles": {
            name: {"VehicleType": "SimpleFlight",
                   "X": float(p[0]), "Y": float(p[1]), "Z": float(p[2])}
            for name, p in spawns.items()
        },
    }


# ──────────────────────────────────────────────────────────────
# Targeting
# ──────────────────────────────────────────────────────────────
def load_policy():
    """Return a function env -> action using the trained PPO model."""
    from stable_baselines3 import PPO
    from evaluate_rl import load_vecnorm_stats

    model      = PPO.load(os.path.join(HERE, "ppo_drone_swarm"), device="cpu")
    stats_path = os.path.join(HERE, "vecnormalize.pkl")
    if not os.path.exists(stats_path):
        raise SystemExit("vecnormalize.pkl not found; run train_rl.py first.")
    vecnorm = load_vecnorm_stats(stats_path)

    def act(env):
        obs = vecnorm.normalize_obs(env.get_state())
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return act


def record_shots(env, shots):
    """Wrap each effector so successful interceptions can be drawn."""
    for eff in env.effectors:
        original = eff.try_intercept

        def wrapped(drone, eff=eff, original=original):
            hit = original(drone)
            if hit:
                shots.append((eff.position.copy(), drone.position.copy()))
            return hit

        eff.try_intercept = wrapped


# ──────────────────────────────────────────────────────────────
# AirSim display
# ──────────────────────────────────────────────────────────────
class AirSimView:
    def __init__(self, client, env, lift, model_scale=3.0, marker_size=6.0):
        import airsim
        self.airsim = airsim
        self.client = client
        self.lift   = lift
        self.marker_size = marker_size

        names = set(client.listVehicles())
        missing = [f"Defender{e.id}" for e in env.effectors
                   if f"Defender{e.id}" not in names]
        if missing:
            raise SystemExit(
                f"The simulator has no vehicle named {missing[0]}. Start it with "
                f"the settings file from --write-settings.")

        hostiles = sorted(n for n in names if n.startswith("Hostile"))
        spawns   = defender_spawns(env, lift)
        spawns.update(hostile_spawns(len(hostiles)))
        self.spawns = spawns

        ids = pick_drone_ids(env.drones, len(hostiles))
        self.vehicle_of = dict(zip(ids, hostiles))

        # The stock quadrotor is under a metre wide: enlarge it to be visible
        scale = self.airsim.Vector3r(model_scale, model_scale, model_scale)
        for name in list(self.vehicle_of.values()) + sorted(
                n for n in names if n.startswith("Defender")):
            client.simSetObjectScale(name, scale)

    def _vec(self, p):
        return self.airsim.Vector3r(float(p[0]), float(p[1]), float(p[2]))

    def set_pose(self, name, world_ned, yaw=0.0):
        # AirSim measures a vehicle's pose from that vehicle's own start point
        local = world_ned - self.spawns[name]
        pose  = self.airsim.Pose(self._vec(local),
                                 self.airsim.to_quaternion(0.0, 0.0, float(yaw)))
        self.client.simSetVehiclePose(pose, True, vehicle_name=name)

    def place_defenders(self, env):
        for eff in env.effectors:
            self.set_pose(f"Defender{eff.id}", to_ned(eff.position, self.lift))

    def draw(self, env, positions, alive, shots, duration):
        """One frame: move models, then redraw all markers."""
        by_color = {}
        for d in env.drones:
            name = self.vehicle_of.get(d.id)
            if d.id in alive:
                ned = to_ned(positions[d.id], self.lift)
                if name:
                    heading = np.arctan2(d.velocity[1], d.velocity[0])
                    self.set_pose(name, ned, heading)
                # marker sits just above the model so both stay visible
                by_color.setdefault(env.swarm_colors[d.swarm_id], []).append(
                    self._vec(ned + np.array([0.0, 0.0, -1.5])))
            elif name:
                parked = self.spawns[name].copy()
                parked[2] = PARKED_Z
                self.set_pose(name, parked)

        for color, points in by_color.items():
            self.client.simPlotPoints(points, COLORS.get(color, WHITE),
                                      size=self.marker_size, duration=duration)

        self.client.simPlotPoints(
            [self._vec(to_ned(env.target, self.lift))], RED,
            size=self.marker_size * 3, duration=duration)

        for eff in env.effectors:
            color = GREEN if eff.can_fire() else ORANGE
            angles = np.linspace(0, 2 * np.pi, 49)
            ring = [self._vec(to_ned(eff.position + eff.range * np.array(
                        [np.cos(a), np.sin(a), 0.0]), self.lift)) for a in angles]
            self.client.simPlotLineStrip(ring, color, thickness=6.0,
                                         duration=duration)

        for start, end in shots:
            self.client.simPlotLineList(
                [self._vec(to_ned(start, self.lift)),
                 self._vec(to_ned(end, self.lift))],
                YELLOW, thickness=15.0, duration=duration)


def run_episode(view, env, act, step_time, substeps):
    shots = []
    record_shots(env, shots)
    view.place_defenders(env)
    frame_time = step_time / substeps

    while not env.is_done() and env.time_step < MAX_STEPS:
        before = {d.id: d.position.copy() for d in env.drones}
        alive  = {d.id for d in env.drones if d.alive}

        shots.clear()
        env.step(rl_action=act(env) if act else None)

        # Blend between the previous and new positions for smooth motion
        for k in range(1, substeps + 1):
            started = time.perf_counter()
            t = k / substeps
            positions = {d.id: before[d.id] + (d.position - before[d.id]) * t
                         for d in env.drones}
            last = k == substeps
            view.draw(env, positions,
                      {d.id for d in env.drones if d.alive} if last else alive,
                      shots if last else [],
                      duration=frame_time * 1.5)
            time.sleep(max(0.0, frame_time - (time.perf_counter() - started)))

        info = env.get_info()
        print(f"Step {info['time_step']:4d} | Alive: {info['alive_drones']:3d} | "
              f"Damage: {info['damage']:3d} | Accuracy: {info['accuracy_pct']}%")

    return env.get_accuracy()


# ──────────────────────────────────────────────────────────────
# Command line
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--write-settings", action="store_true",
                        help="write airsim_settings.json and exit")
    parser.add_argument("--vehicles", type=int, default=42,
                        help="drones shown as 3D models (with --write-settings); "
                             "the rest are markers only")
    parser.add_argument("--lift", type=float, default=5.0,
                        help="metres to raise the scene; use the same value for "
                             "both commands")
    parser.add_argument("--model-scale", type=float, default=3.0,
                        help="size multiplier for the drone models")
    parser.add_argument("--marker-size", type=float, default=6.0,
                        help="size of the swarm-colour dots")
    parser.add_argument("--policy", choices=["heuristic", "rl"], default="heuristic")
    parser.add_argument("--strategy", default=STRATEGY_THREAT,
                        choices=[STRATEGY_CLOSEST, STRATEGY_FASTEST,
                                 STRATEGY_THREAT, STRATEGY_PREDICTED])
    parser.add_argument("--step-time", type=float, default=0.8,
                        help="real seconds per simulation step")
    parser.add_argument("--substeps", type=int, default=8,
                        help="display frames per simulation step")
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    args = parser.parse_args()

    if args.write_settings:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(build_settings(args.vehicles, args.lift), f, indent=2)
        print(f"Wrote {SETTINGS_PATH}\n\nStart the simulator (PowerShell):\n")
        print(f'& "{SIM_EXE}" -settings="{SETTINGS_PATH}" '
              f'-windowed -ResX=1280 -ResY=720')
        return

    import airsim
    act = load_policy() if args.policy == "rl" else None
    env = Environment(num_effectors=NUM_EFFECTORS, strategy=args.strategy)

    client = airsim.MultirotorClient(ip=args.ip, port=args.port)
    client.confirmConnection()
    view = AirSimView(client, env, args.lift,
                      args.model_scale, args.marker_size)
    print(f"{len(view.vehicle_of)} of {env.num_drones} drones shown as models.")

    result = run_episode(view, env, act, args.step_time, max(1, args.substeps))

    print("\nEpisode complete")
    for key, value in result.items():
        print(f"  {key:<18}: {value}")


if __name__ == "__main__":
    main()
