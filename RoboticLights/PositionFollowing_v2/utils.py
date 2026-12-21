import numpy as np

def cart2spherical(vector):
    """Return (azimuth, elevation) in radians.
    azimuth: atan2(y, x). elevation: angle above the XY plane (-90..90 deg)."""
    v = np.asarray(vector, dtype=np.float64)
    v = v / np.linalg.norm(v)
    azimuth = np.arctan2(v[1], v[0])
    elevation = np.arcsin(np.clip(v[2], -1.0, 1.0))
    return np.array((azimuth, elevation))