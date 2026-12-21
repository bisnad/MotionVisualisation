import json
import numpy as np
import utils

config = {"dmx_controller": None,
          "light_setup_file": "configs/light_setup_circle8.json"}

def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0

class LightSetup:

    def __init__(self, config):
        self.dmx_controller = config["dmx_controller"]
        self._loadLightSetup(config["light_setup_file"])

    def _loadLightSetup(self, file_path):
        with open(file_path) as f:
            self.light_setup = json.load(f)

        self.pos_scale = np.array(self.light_setup["pos_scale"], dtype=np.float64)
        self.light_pan_flip = float(self.light_setup["light_pan_flip"])
        self.light_tilt_flip = float(self.light_setup["light_tilt_flip"])
        self.light_positions = np.array(self.light_setup["light_positions"], dtype=np.float64)
        self.light_orientations = np.array(self.light_setup["light_orientations"], dtype=np.float64)  # [yaw, pitch] deg
        self.flip_block_active = bool(self.light_setup["flip_block_active"])

        self.pan_range = self.dmx_controller.pan_range
        self.tilt_range = self.dmx_controller.tilt_range

        self.light_count = self.light_positions.shape[0]
        assert self.light_orientations.shape[0] == self.light_count
        self.light_pans = np.zeros(self.light_count, dtype=np.float32)
        self.light_tilts = np.zeros(self.light_count, dtype=np.float32)

    def _unwrap_pan(self, light_nr, pan):
        """Pick the equivalent angle (pan + k*360) inside the pan range
        that is closest to the previous pan, so the head never takes the long way round."""
        half = self.pan_range / 2.0
        prev = float(self.light_pans[light_nr])
        k_max = int(np.ceil(self.pan_range / 360.0)) + 1
        candidates = [pan + 360.0 * k for k in range(-k_max, k_max + 1)]
        candidates = [c for c in candidates if -half <= c <= half]
        if not candidates:
            return float(np.clip(pan, -half, half))
        return min(candidates, key=lambda c: abs(c - prev))

    def update_pan_tilt(self, target_positions, light_indices=None):
        """target_positions[i] is aimed at light light_indices[i] (defaults to light i)."""
        target_positions = np.asarray(target_positions, dtype=np.float64).reshape(-1, 3)
        if light_indices is None:
            light_indices = range(min(len(target_positions), self.light_count))

        for target_pos, light_nr in zip(target_positions, light_indices):
            if not (0 <= light_nr < self.light_count):
                continue

            target_pos = target_pos * self.pos_scale
            light_pos = self.light_positions[light_nr].copy()

            # mirror x for both if the light hangs above the target
            if light_pos[2] > target_pos[2]:
                target_pos[0] *= -1.0
                light_pos[0] *= -1.0

            target_dir = target_pos - light_pos
            norm = np.linalg.norm(target_dir)
            if norm < 1e-6:
                continue
            target_dir /= norm

            azimuth, elevation = np.degrees(utils.cart2spherical(target_dir))

            # remove the light's own mounting rotation
            pan = _wrap180(azimuth - self.light_orientations[light_nr][0])
            tilt = elevation - self.light_orientations[light_nr][1]

            pan *= self.light_pan_flip
            tilt *= self.light_tilt_flip

            if self.flip_block_active:
                pan = self._unwrap_pan(light_nr, pan)
            else:
                pan = float(np.clip(pan, -self.pan_range / 2, self.pan_range / 2))
            tilt = float(np.clip(tilt, -self.tilt_range / 2, self.tilt_range / 2))

            self.light_pans[light_nr] = pan
            self.light_tilts[light_nr] = tilt