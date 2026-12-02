import numpy as np
from scipy.spatial.transform import Rotation


def sdk_pose_to_si(raw, *, position_scale=1e-6, angle_scale=1e-3):
    """SDK feedback: micrometres, millidegrees; xyz extrinsic RPY."""
    raw = np.asarray(raw, dtype=np.float64)
    return np.r_[raw[:3] * position_scale,
                 Rotation.from_euler("xyz", raw[3:] * angle_scale, degrees=True).as_rotvec()]
