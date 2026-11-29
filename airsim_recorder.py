"""
airsim_recorder.py — save each AirSim run into its own folder.

recordings/<date_time>_<policy>/
    video.mp4      third-person view, with labels and a scoreboard
    steps.csv      scoreboard after every simulation step
    drones.csv     every drone's position after every step
    summary.json   run options, random seed and final metrics
recordings/index.csv  one line per run
"""
import csv
import json
import os
from datetime import datetime

import numpy as np

STEP_FIELDS  = ["time_step", "alive_drones", "damage", "total_shots", "hits",
                "accuracy_pct", "interception_rate"]
DRONE_FIELDS = ["time_step", "drone_id", "swarm", "x", "y", "z", "alive"]
INDEX_FIELDS = ["run", "status", "policy", "strategy", "seed", "steps",
                "total_shots", "hits", "damage_taken", "interception_rate"]


def project(point, camera_position, pitch, width, height, fov_deg=90.0):
    """
    Pixel position of a world (NED) point for a camera looking along +X,
    tilted by `pitch` radians (negative = downwards). None if behind it.
    """
    dx, dy, dz = np.asarray(point, dtype=float) - camera_position
    forward = dx * np.cos(pitch) - dz * np.sin(pitch)
    down    = dx * np.sin(pitch) + dz * np.cos(pitch)
    if forward <= 0.1:
        return None
    focal = (width / 2) / np.tan(np.radians(fov_deg) / 2)
    return (int(width / 2 + focal * dy / forward),
            int(height / 2 + focal * down / forward))


class Recorder:
    def __init__(self, root, options, fps):
        import cv2
        self.cv2     = cv2
        self.root    = root
        self.options = options
        self.fps     = fps
        self.video   = None
        self.frames  = 0

        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base  = f"{stamp}_{options['policy']}"
        name, n = base, 2
        while os.path.exists(os.path.join(root, name)):
            name, n = f"{base}_{n}", n + 1
        self.name   = name
        self.folder = os.path.join(root, name)
        os.makedirs(self.folder)

        self._step_file  = open(os.path.join(self.folder, "steps.csv"), "w",
                                newline="", encoding="utf-8")
        self._drone_file = open(os.path.join(self.folder, "drones.csv"), "w",
                                newline="", encoding="utf-8")
        self._steps  = csv.DictWriter(self._step_file, STEP_FIELDS,
                                      extrasaction="ignore")
        self._drones = csv.writer(self._drone_file)
        self._steps.writeheader()
        self._drones.writerow(DRONE_FIELDS)

    def log_step(self, env):
        self._steps.writerow(env.get_info())
        for d in env.drones:
            self._drones.writerow(
                [env.time_step, d.id, env.swarm_labels[d.swarm_id],
                 *np.round(d.position, 3), int(d.alive)])

    def add_frame(self, image, labels, lines):
        """
        image  : BGR array from the camera
        labels : list of (text, (px, py), bgr colour)
        lines  : scoreboard text, top-left
        """
        cv2   = self.cv2
        frame = np.ascontiguousarray(image)
        font  = cv2.FONT_HERSHEY_SIMPLEX

        def text(value, position, scale, colour):
            # Offset shadow at the same thickness: changing the thickness also
            # changes the character widths in newer OpenCV versions
            shadow = (position[0] + 2, position[1] + 2)
            cv2.putText(frame, value, shadow, font, scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, value, position, font, scale, colour, 2, cv2.LINE_AA)

        for value, (px, py), colour in labels:
            (w, _), _ = cv2.getTextSize(value, font, 0.6, 2)
            text(value, (px - w // 2, py), 0.6, colour)
        for i, value in enumerate(lines):
            text(value, (16, 30 + 28 * i), 0.7, (255, 255, 255))

        if self.video is None:
            height, width = frame.shape[:2]
            self.video = cv2.VideoWriter(
                os.path.join(self.folder, "video.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
            if not self.video.isOpened():
                raise RuntimeError("Could not open the video file for writing.")
        self.video.write(frame)
        self.frames += 1

    def close(self, env, status):
        """Finish the files. Safe to call for interrupted runs."""
        if self.video is not None:
            self.video.release()
        self._step_file.close()
        self._drone_file.close()

        result  = env.get_accuracy()
        summary = {"run": self.name, "status": status, **self.options,
                   "steps": env.time_step, "video_frames": self.frames,
                   "video_fps": self.fps, "result": result}
        with open(os.path.join(self.folder, "summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        index = os.path.join(self.root, "index.csv")
        new   = not os.path.exists(index)
        try:
            with open(index, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, INDEX_FIELDS, extrasaction="ignore")
                if new:
                    writer.writeheader()
                writer.writerow({**summary, **result})
        except PermissionError:
            print("index.csv is open in another program; this run was not added to it.")
