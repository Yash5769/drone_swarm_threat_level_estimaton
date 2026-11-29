"""
airsim_turrets.py — ground-based defence turrets built from AirSim's basic
shapes: a round pad, a body, a dome and a barrel that turns to face its target.
Display only; the interception rules stay in effector.py.
"""
import os
import tempfile

import numpy as np

GROUND_Z = 0.15      # NED height of the street around the defences in AirSimNH

# part name -> (asset, (x, y, z) size in metres, height of its centre)
PARTS = {
    "Pad"   : ("Cylinder", (6.0, 6.0, 0.8), 0.4),
    "Body"  : ("Cube",     (3.2, 3.2, 1.6), 1.6),
    "Dome"  : ("Sphere",   (2.8, 2.8, 2.8), 2.7),
    "Barrel": ("Cylinder", (0.6, 0.6, 4.5), None),    # placed by aim()
}
PIVOT_HEIGHT  = 3.0
BARREL_LENGTH = PARTS["Barrel"][1][2]

# BGR colours painted onto the turrets
PAINT = {
    "ready" : (40, 170, 40),
    "reload": (0, 110, 230),
    "dark"  : (40, 40, 40),
}


class Turrets:
    def __init__(self, client, effectors, size=1.0):
        import airsim
        import cv2
        self.airsim = airsim
        self.client = client
        self.size   = size
        self._painted = {}

        self.textures = {}
        folder = tempfile.mkdtemp(prefix="airsim_turret_")
        for name, bgr in PAINT.items():
            path = os.path.join(folder, f"{name}.png")
            cv2.imwrite(path, np.full((16, 16, 3), bgr, dtype=np.uint8))
            self.textures[name] = path

        self.bases = {
            e.id: np.array([e.position[0], e.position[1], GROUND_Z])
            for e in effectors
        }
        # Objects stay in the simulator between runs, so rebuild them
        for old in client.simListSceneObjects("Turret_.*"):
            client.simDestroyObject(old)
        self.names = {}
        run = os.urandom(3).hex()     # destroyed names are not reusable at once
        for eff in effectors:
            for part, (asset, dims, height) in PARTS.items():
                centre = self.pivot(eff.id) if height is None else (
                    self.bases[eff.id] - [0.0, 0.0, height * size])
                wanted = f"Turret_{eff.id}_{part}_{run}"
                name = client.simSpawnObject(
                    wanted, asset, self._pose(centre),
                    self._vec([d * size for d in dims]), False)
                if not name:
                    raise RuntimeError(f"AirSim could not create {wanted}.")
                self.names[eff.id, part] = name
            self._paint(eff.id, "Pad", "dark")
            self._paint(eff.id, "Barrel", "dark")
            self.aim(eff.id, self.pivot(eff.id) + [10.0, 0.0, -6.0])

    def _vec(self, p):
        return self.airsim.Vector3r(float(p[0]), float(p[1]), float(p[2]))

    def _pose(self, position, pitch=0.0, yaw=0.0):
        return self.airsim.Pose(self._vec(position),
                                self.airsim.to_quaternion(pitch, 0.0, yaw))

    def _paint(self, eff_id, part, colour):
        if self._painted.get((eff_id, part)) != colour:
            self.client.simSetObjectMaterialFromTexture(
                self.names[eff_id, part], self.textures[colour])
            self._painted[eff_id, part] = colour

    def pivot(self, eff_id):
        return self.bases[eff_id] - [0.0, 0.0, PIVOT_HEIGHT * self.size]

    def muzzle(self, eff_id, target):
        """Tip of the barrel when pointed at `target` (NED)."""
        direction = np.asarray(target, dtype=float) - self.pivot(eff_id)
        direction /= max(np.linalg.norm(direction), 1e-6)
        return self.pivot(eff_id) + direction * BARREL_LENGTH * self.size

    def aim(self, eff_id, target):
        pivot  = self.pivot(eff_id)
        tip    = self.muzzle(eff_id, target)
        dx, dy, dz = tip - pivot
        # A cylinder stands upright; tip it over towards the target
        tilt = np.arctan2(np.hypot(dx, dy), -dz)
        self.client.simSetObjectPose(
            self.names[eff_id, "Barrel"],
            self._pose((pivot + tip) / 2, pitch=-tilt, yaw=np.arctan2(dy, dx)),
            True)

    def show_status(self, eff_id, ready):
        colour = "ready" if ready else "reload"
        self._paint(eff_id, "Body", colour)
        self._paint(eff_id, "Dome", colour)
