"""Reuse the installed TRAC-IK library and the existing Piper URDF chain."""
import ctypes
from pathlib import Path
import threading
import weakref
import numpy as np
from scipy.spatial.transform import Rotation
from .types import HardwareError

_NATIVE = Path(__file__).resolve().parent / 'native'
# TRAC-IK/KDL may use shared internal state. Serialize all native instances in this process.
_NATIVE_LOCK = threading.RLock()


def _destroy(lib, handle):
    with _NATIVE_LOCK:
        lib.piper_destroy(handle)


def joints6(value):
    q = np.ascontiguousarray(value, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise HardwareError('IK requires six finite joint angles in radians')
    return q


class PiperKinematics:
    def __init__(self, config):
        self.config = config
        self.limits = np.asarray(config['joint_limits_rad'], dtype=np.float64)
        ik = config['ik']
        self.tip = ik['tcp_frame']
        try:
            self.lib = ctypes.CDLL(str(_NATIVE / 'libpiper_trac.so'))
        except OSError as error:
            raise HardwareError('TRAC-IK bridge is unavailable; run bash scripts/build_ik.sh') from error
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.lib.piper_ik_abi.restype = ctypes.c_int
        if self.lib.piper_ik_abi() != 1:
            raise HardwareError('TRAC-IK bridge ABI mismatch; rebuild it')
        self.lib.piper_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, pointer, pointer, ctypes.c_double]
        self.lib.piper_create.restype = ctypes.c_void_p
        self.lib.piper_destroy.argtypes = [ctypes.c_void_p]
        self.lib.piper_destroy.restype = None
        self.lib.piper_fk.argtypes = [ctypes.c_void_p, pointer, pointer, pointer, ctypes.c_int]
        self.lib.piper_fk.restype = ctypes.c_int
        self.lib.piper_ik.argtypes = [ctypes.c_void_p, pointer, pointer, pointer, pointer, pointer, pointer]
        self.lib.piper_ik.restype = ctypes.c_int
        with _NATIVE_LOCK:
            self.handle = self.lib.piper_create((_NATIVE / 'piper_kinematics.urdf').read_bytes(),
                                                self.tip.encode(), np.ascontiguousarray(self.limits[:, 0]),
                                                np.ascontiguousarray(self.limits[:, 1]), ik['timeout_s'])
        if not self.handle:
            raise HardwareError('Cannot initialize the six-joint Piper TRAC-IK chain')
        self._finalizer = weakref.finalize(self, _destroy, self.lib, self.handle)

    def forward(self, joints, *, flange=False):
        q = joints6(joints)
        p, r = np.zeros(3), np.zeros((3, 3))
        with _NATIVE_LOCK:
            if not self.handle or self.lib.piper_fk(self.handle, q, p, r, int(flange)) < 0:
                raise HardwareError('Piper FK failed')
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = r, p
        if not np.isfinite(result).all():
            raise HardwareError('Piper FK returned nonfinite values')
        return result

    def solve(self, pose, seed, lower=None, upper=None):
        pose = np.asarray(pose, dtype=np.float64)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-8) or
                not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-8)):
            raise HardwareError('IK requires a finite rigid transform')
        lower = np.maximum(joints6(self.limits[:, 0] if lower is None else lower), self.limits[:, 0])
        upper = np.minimum(joints6(self.limits[:, 1] if upper is None else upper), self.limits[:, 1])
        if np.any(lower >= upper):
            return None
        seed = np.ascontiguousarray(np.clip(joints6(seed), lower, upper))
        result = np.zeros(6)
        with _NATIVE_LOCK:
            if not self.handle:
                raise HardwareError('IK solver is closed')
            rc = self.lib.piper_ik(self.handle, seed, np.ascontiguousarray(pose[:3, 3]),
                                   np.ascontiguousarray(pose[:3, :3]), lower, upper, result)
        if rc < 0:
            return None
        if not np.isfinite(result).all() or np.any(result < lower - 1e-9) or np.any(result > upper + 1e-9):
            return None
        actual = self.forward(result)
        if (np.linalg.norm(actual[:3, 3] - pose[:3, 3]) > self.config['ik']['position_tolerance_m'] or
                Rotation.from_matrix(actual[:3, :3] @ pose[:3, :3].T).magnitude() > self.config['ik']['rotation_tolerance_rad']):
            return None
        return result

    def verify_sdk_model(self, dh_is_offset):
        from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
        sdk = C_PiperForwardKinematics(dh_is_offset)
        for q in ([0., 0., 0., 0., 0., 0.], [.4, 1., -1.3, .2, .4, -.3], [-.6, .7, -.4, -.4, -.5, .6]):
            model = self.forward(q, flange=True)
            raw = np.asarray(sdk.CalFK(q)[-1])
            rotation = Rotation.from_euler('xyz', raw[3:], degrees=True).as_matrix()
            if (np.linalg.norm(model[:3, 3] - raw[:3] * .001) > .0005 or
                    Rotation.from_matrix(model[:3, :3] @ rotation.T).magnitude() > .001):
                raise HardwareError('IK model differs from SDK FK; check DH offsets/model before enabling')

    def close(self):
        with _NATIVE_LOCK:
            if self.handle:
                self._finalizer()
                self.handle = None
