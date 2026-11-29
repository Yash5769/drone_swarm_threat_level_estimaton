"""
airsim_bridge.py — show the drone swarm simulation inside AirSim.

The Python Environment stays in charge of movement and interception.
AirSim only displays it: the defences are turrets on the ground (see
airsim_turrets.py), drone models are teleported to the simulated positions, and coloured markers show swarm membership and shots. The view is
a fixed third-person camera behind the defence, and every run is saved under
recordings/ (see airsim_recorder.py).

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

from airsim_recorder import Recorder, project
from airsim_turrets import GROUND_Z, Turrets
from environment import (Environment,
                         STRATEGY_CLOSEST, STRATEGY_FASTEST,
                         STRATEGY_THREAT,  STRATEGY_PREDICTED)

HERE          = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(HERE, "airsim_settings.json")
SIM_EXE       = os.path.join(os.path.expanduser("~"), "Downloads", "AirSimNH",
                             "AirSimNH", "WindowsNoEditor", "AirSimNH.exe")

RECORDINGS    = os.path.join(HERE, "recordings")

NUM_EFFECTORS = 3
CAMERA        = "Camera"     # vehicle that carries the third-person view
VIDEO_SIZE    = (1280, 720)
TRACER_TIME   = 0.6          # seconds a shot line stays visible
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


def hostile_spawns(count):
    """Start positions in a grid ahead of the defenders; moved on frame one."""
    return {
        f"Hostile{i:02d}": np.array([30.0 + 3.0 * (i // 7),
                                     3.0 * (i % 7) - 9.0,
                                     -20.0])
        for i in range(count)
    }


def camera_pose(distance, height, lift):
    """
    Third-person viewpoint: `distance` metres behind the target and `height`
    metres above the defence, tilted down at a point just ahead of the target.
    Returns (NED position, pitch in radians).
    """
    position = np.array([-distance, 0.0, -(lift + height)])
    pitch    = -np.arctan2(height, distance + 12.0)
    return position, float(pitch)


def build_settings(num_vehicles, camera_position):
    env    = Environment(num_effectors=NUM_EFFECTORS)
    spawns = {CAMERA: camera_position}
    spawns.update(hostile_spawns(min(num_vehicles, env.num_drones)))

    vehicles = {
        name: {"VehicleType": "SimpleFlight",
               "X": float(p[0]), "Y": float(p[1]), "Z": float(p[2])}
        for name, p in spawns.items()
    }
    vehicles[CAMERA]["IsFpvVehicle"] = True      # the window shows its camera

    return {
        "SettingsVersion": 1.2,
        "SimMode": "Multirotor",
        # No flight dynamics: vehicles stay exactly where the bridge puts them
        "PhysicsEngineName": "ExternalPhysicsEngine",
        "ViewMode": "Fpv",
        "CameraDefaults": {"CaptureSettings": [
            {"ImageType": 0, "Width": VIDEO_SIZE[0], "Height": VIDEO_SIZE[1],
             "FOV_Degrees": 90}]},
        "Vehicles": vehicles,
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
                shots.append((eff.id, drone.position.copy()))
            return hit

        eff.try_intercept = wrapped


# ──────────────────────────────────────────────────────────────
# AirSim display
# ──────────────────────────────────────────────────────────────
class AirSimView:
    def __init__(self, client, env, lift, model_scale=3.0, marker_size=6.0,
                 defence_size=1.0, camera=None):
        import airsim
        self.airsim = airsim
        self.client = client
        self.lift   = lift
        self.marker_size = marker_size

        self.camera_position, self.camera_pitch = camera or camera_pose(55, 45, lift)

        names = set(client.listVehicles())
        # "Defender" vehicles mean the simulator still has the old settings
        if CAMERA not in names or any(n.startswith("Defender") for n in names):
            raise SystemExit(
                "The simulator is using old settings. Start it with "
                f"the settings file from --write-settings (restart it if open).")

        hostiles = sorted(n for n in names if n.startswith("Hostile"))
        spawns   = {CAMERA: self.camera_position}
        spawns.update(hostile_spawns(len(hostiles)))
        # Ask the simulator where the camera started, so that changing the
        # camera options does not require a restart
        start = client.simGetObjectPose(CAMERA).position
        if not np.isnan(start.x_val):
            spawns[CAMERA] = np.array([start.x_val, start.y_val, start.z_val])
        self.spawns = spawns

        ids = pick_drone_ids(env.drones, len(hostiles))
        self.vehicle_of = dict(zip(ids, hostiles))

        # The stock quadrotor is under a metre wide: enlarge it to be visible
        for name in self.vehicle_of.values():
            client.simSetObjectScale(name, self.airsim.Vector3r(
                model_scale, model_scale, model_scale))

        self.turrets      = Turrets(client, env.effectors, defence_size)
        self.defence_size = defence_size

    def _vec(self, p):
        return self.airsim.Vector3r(float(p[0]), float(p[1]), float(p[2]))

    def set_pose(self, name, world_ned, yaw=0.0):
        # AirSim measures a vehicle's pose from that vehicle's own start point
        local = world_ned - self.spawns[name]
        pose  = self.airsim.Pose(self._vec(local),
                                 self.airsim.to_quaternion(0.0, 0.0, float(yaw)))
        self.client.simSetVehiclePose(pose, True, vehicle_name=name)

    def place_camera(self):
        self.set_pose(CAMERA, self.camera_position)
        self.client.simSetCameraPose(
            "0", self.airsim.Pose(
                self.airsim.Vector3r(0.0, 0.0, 0.0),
                self.airsim.to_quaternion(self.camera_pitch, 0.0, 0.0)),
            vehicle_name=CAMERA)

    def capture(self):
        """One BGR image from the third-person camera."""
        reply = self.client.simGetImages(
            [self.airsim.ImageRequest("0", self.airsim.ImageType.Scene,
                                      False, False)],
            vehicle_name=CAMERA)[0]
        data = np.frombuffer(reply.image_data_uint8, dtype=np.uint8)
        return data.reshape(reply.height, reply.width, -1)[:, :, :3].copy()

    def labels(self, env, width, height):
        """Screen labels for the video: each defender and the target."""
        items = [("TARGET", to_ned(env.target, self.lift), (60, 60, 255))]
        for eff in env.effectors:
            ready = eff.can_fire()
            items.append((f"DEFENCE {eff.id + 1} {'READY' if ready else 'RELOAD'}",
                          self.turrets.pivot(eff.id),
                          (80, 255, 80) if ready else (0, 165, 255)))
        result = []
        for text, point, colour in items:
            pixel = project(point + np.array([0.0, 0.0, -4.0 * self.defence_size]),
                            self.camera_position, self.camera_pitch, width, height)
            if pixel:
                result.append((text, pixel, colour))
        return result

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

        targets = [to_ned(positions[d.id], self.lift)
                   for d in env.drones if d.id in alive]
        fired = {eff_id: to_ned(point, self.lift) for eff_id, point in shots}

        for eff in env.effectors:
            ready = eff.can_fire()
            color = GREEN if ready else ORANGE
            pivot = self.turrets.pivot(eff.id)

            # point at the drone just shot, otherwise at the closest one
            aim = fired.get(eff.id)
            if aim is None and targets:
                aim = min(targets, key=lambda t: np.linalg.norm(t - pivot))
            if aim is not None:
                self.turrets.aim(eff.id, aim)
            self.turrets.show_status(eff.id, ready)

            # range ring just above the ground
            angles = np.linspace(0, 2 * np.pi, 49)
            ring = [self._vec([eff.position[0] + eff.range * np.cos(a),
                               eff.position[1] + eff.range * np.sin(a),
                               GROUND_Z - 0.6]) for a in angles]
            self.client.simPlotLineStrip(ring, color, thickness=18.0,
                                         duration=duration)
            self.client.simPlotStrings(
                [f"DEFENCE {eff.id + 1}"],
                [self._vec(pivot + np.array([0.0, 0.0, -4.0 * self.defence_size]))],
                scale=1.5, color_rgba=color, duration=duration)

        for eff_id, end in fired.items():
            self.client.simPlotLineList(
                [self._vec(self.turrets.muzzle(eff_id, end)), self._vec(end)],
                YELLOW, thickness=25.0, duration=max(duration, TRACER_TIME))


def run_episode(view, env, act, step_time, substeps, recorder=None):
    shots = []
    record_shots(env, shots)
    view.place_camera()
    frame_time = step_time / substeps

    while not env.is_done() and env.time_step < MAX_STEPS:
        before = {d.id: d.position.copy() for d in env.drones}
        alive  = {d.id for d in env.drones if d.alive}

        shots.clear()
        env.step(rl_action=act(env) if act else None)
        info = env.get_info()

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
            if recorder:
                image = view.capture()
                height, width = image.shape[:2]
                recorder.add_frame(
                    image, view.labels(env, width, height),
                    [f"Step {info['time_step']}",
                     f"Attackers alive: {info['alive_drones']} / {env.num_drones}",
                     f"Stopped: {info['hits']}",
                     f"Reached target: {info['damage']}"])
            time.sleep(max(0.0, frame_time - (time.perf_counter() - started)))

        if recorder:
            recorder.log_step(env)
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
    parser.add_argument("--lift", type=float, default=0.0,
                        help="metres to raise the attacking drones and target above "
                             "their simulated height (display only)")
    parser.add_argument("--model-scale", type=float, default=3.0,
                        help="size multiplier for the drone models")
    parser.add_argument("--marker-size", type=float, default=6.0,
                        help="size of the swarm-colour dots")
    parser.add_argument("--defence-size", type=float, default=1.0,
                        help="size multiplier for the ground turrets")
    parser.add_argument("--camera-distance", type=float, default=55.0,
                        help="metres the camera sits behind the target")
    parser.add_argument("--camera-height", type=float, default=45.0,
                        help="metres the camera sits above the defence")
    parser.add_argument("--episodes", type=int, default=1,
                        help="number of simulations to run in a row")
    parser.add_argument("--seed", type=int,
                        help="repeat a particular run (default: random)")
    parser.add_argument("--no-record", action="store_true",
                        help="do not save this run under recordings/")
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
    camera = camera_pose(args.camera_distance, args.camera_height, args.lift)

    if args.write_settings:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(build_settings(args.vehicles, camera[0]), f, indent=2)
        print(f"Wrote {SETTINGS_PATH}\n\nStart the simulator (PowerShell):\n")
        print(f'& "{SIM_EXE}" -settings="{SETTINGS_PATH}" '
              f'-windowed -ResX=1280 -ResY=720')
        return

    import airsim
    act = load_policy() if args.policy == "rl" else None

    client = airsim.MultirotorClient(ip=args.ip, port=args.port)
    client.confirmConnection()
    substeps = max(1, args.substeps)

    for episode in range(args.episodes):
        seed = (args.seed + episode if args.seed is not None
                else int.from_bytes(os.urandom(4), "little"))
        np.random.seed(seed)
        env  = Environment(num_effectors=NUM_EFFECTORS, strategy=args.strategy)
        client.simFlushPersistentMarkers()
        view = AirSimView(client, env, args.lift, args.model_scale,
                          args.marker_size, args.defence_size, camera)
        print(f"\nSimulation {episode + 1}/{args.episodes} (seed {seed}): "
              f"{len(view.vehicle_of)} of {env.num_drones} drones shown as models.")

        recorder = None
        if not args.no_record:
            options = {"policy": args.policy, "seed": seed,
                       "strategy": args.strategy if args.policy != "rl" else "",
                       "step_time": args.step_time, "substeps": substeps}
            recorder = Recorder(RECORDINGS, options,
                                fps=substeps / args.step_time)

        status = "interrupted"
        try:
            result = run_episode(view, env, act, args.step_time, substeps, recorder)
            status = "complete"
        finally:
            if recorder:
                recorder.close(env, status)
                print(f"Saved ({status}): {recorder.folder}")

        print("Episode complete")
        for key, value in result.items():
            print(f"  {key:<18}: {value}")


if __name__ == "__main__":
    main()
