import time
import threading
import numpy as np
from .types import RobotSample, HardwareError, Command
from .control import quantize_target, state_vector


class MockRobot:
    def __init__(self, config, *, fault_after=None, control_gripper=True):
        self.config = config
        self.control_gripper = control_gripper
        self.connected = False
        self.armed = False
        self.joints = np.array([0., 1.1228, -.28893, 0., -.74666, 1.5708])
        from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
        self.fk = C_PiperForwardKinematics(config.get('dh_is_offset', 1))
        self.opening = config['gripper_open_m']
        self.reads, self.fault_after = 0, fault_after
        self.commands = []
        self.last_command = None
        self.firmware = 'MOCK'
        self.control_lock = threading.RLock()
        self.holds = 0

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.hold()
        self.connected = False

    def read_sample(self):
        self.reads += 1
        if self.fault_after is not None and self.reads > self.fault_after:
            raise HardwareError('Injected robot status fault')
        from .pose_utils import sdk_pose_to_si
        pose = sdk_pose_to_si(self.fk.CalFK(self.joints.tolist())[-1], position_scale=.001, angle_scale=1)
        return RobotSample(time.monotonic(), pose,
                           self.joints.copy(), self.opening, .8 if self.opening < .02 else 0.,
                           {'ctrl_mode': 1, 'arm_status': 0, 'err_code': 0},
                           {'source': 'mock', 'gripper_enabled': self.armed, 'firmware': 'MOCK'})

    def get_robot_status(self):
        return self.read_sample().status

    def get_joint_positions(self):
        return self.joints.copy()

    def get_ee_pose(self):
        return self.read_sample().pose

    def get_gripper_state(self):
        return {'opening_m': self.opening, 'enabled': self.armed}

    def forward_position(self, joints):
        return np.asarray(self.fk.CalFK(list(joints))[-1][:3]) * .001

    def enable(self, *, prepare_target=None):
        state = state_vector(self.read_sample(), self.config)
        if prepare_target is not None:
            state = prepare_target(state)
        self.armed = True
        return self.send_target(state)

    def send_target(self, target):
        if not self.armed:
            raise HardwareError('Arm is not enabled')
        _, opening, actual = quantize_target(target, self.config)
        stamp = time.monotonic()
        self.last_command = Command(actual, stamp, time.monotonic())
        self.commands.append(self.last_command)
        # Deliberate lag proves that labels are targets, not next measured states.
        self.joints += .6 * (actual[:6] - self.joints)
        if self.control_gripper:
            self.opening += .6 * (opening * 1e-6 - self.opening)
        return self.last_command

    def hold(self):
        if self.armed:
            self.holds += 1
            self.armed = False


class MockCamera:
    def __init__(self, config=None):
        self.config = config or {"fps": 30, "width": 640, "height": 480, "device": "image"}
        self.sequence = 0
        self.closed = False
        self.deadline = time.monotonic()

    def open(self):
        return {"backend": "mock", **self.config}

    def read(self):
        time.sleep(max(0, self.deadline - time.monotonic()))
        self.deadline = time.monotonic() + 1 / self.config["fps"]
        if self.config.get("fault_after") is not None and self.sequence >= self.config["fault_after"]:
            raise HardwareError("Injected camera disconnect")
        width, height = self.config["width"], self.config["height"]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[..., 0] = (np.arange(width, dtype=np.uint16) % 256)[None, :]
        rgb[..., 1] = 80 if self.config.get("device") == "image" else 160
        rgb[..., 2] = self.sequence % 256
        self.sequence += 1
        stamp = time.monotonic()
        return rgb, stamp, stamp, "mock_monotonic", 0.0

    def close(self):
        self.closed = True
