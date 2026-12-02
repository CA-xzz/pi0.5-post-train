import threading
import time
from types import SimpleNamespace as NS
import numpy as np
import pytest
from piper_pi05.robot import PiperRobot, FEEDBACK_IDS, DRIVER_IDS
from piper_pi05.types import HardwareError


class FakeSDK:
    def __init__(self):
        self.snapshot_lock = threading.RLock()
        self.receive_times = {}
        self.calls = []
        self.status = NS(ctrl_mode=1, arm_status=0, mode_feed=0, teach_status=0, motion_status=0, err_code=0)
        self.gripper = NS(grippers_angle=40000, grippers_effort=1000, status_code=0x40)
        self.refresh()

    def refresh(self):
        self.receive_times = {i: {"monotonic": time.monotonic(), "socketcan_realtime": time.time()} for i in FEEDBACK_IDS + DRIVER_IDS}

    def EnableFkCal(self):
        self.calls.append(("EnableFkCal",))

    def SetSDKGripperRangeParam(self, minimum, maximum):
        self.calls.append(('SetSDKGripperRangeParam', minimum, maximum))

    def ConnectPort(self, **kwargs):
        self.calls.append(("ConnectPort", kwargs))

    def DisconnectPort(self):
        self.calls.append(("DisconnectPort",))

    def SearchPiperFirmwareVersion(self):
        self.calls.append(("SearchPiperFirmwareVersion",))

    def GetPiperFirmwareVersion(self):
        return "S-V1.0.0"

    def GetArmStatus(self):
        return NS(time_stamp=time.time(), arm_status=self.status)

    def GetArmJointMsgs(self):
        return NS(time_stamp=time.time(), joint_state=NS(**{f"joint_{i}": 1000 * i for i in range(1, 7)}))

    def GetArmEndPoseMsgs(self):
        return NS(time_stamp=time.time(), end_pose=NS(X_axis=100000, Y_axis=200000, Z_axis=300000,
                                                     RX_axis=0, RY_axis=0, RZ_axis=90000))

    def GetArmGripperMsgs(self):
        return NS(time_stamp=time.time(), gripper_state=self.gripper)

    def GetFK(self, mode):
        return [[100, 200, 300, 0, 0, 90]] * 6

    def MotionCtrl_1(self, **kwargs):
        self.calls.append(("MotionCtrl_1", kwargs))

    def GripperCtrl(self, *args):
        self.calls.append(("GripperCtrl", *args))

    def MotionCtrl_2(self, *args):
        self.calls.append(('MotionCtrl_2', *args))
        self.status.ctrl_mode = args[0]
        self.refresh()

    def JointCtrl(self, *args):
        self.calls.append(('JointCtrl', *args))

    def EnableArm(self, *args):
        self.calls.append(('EnableArm', *args))

    def GetArmEnableStatus(self):
        return [True] * 6


def test_sdk_passive_connect_and_units(config):
    sdk = FakeSDK()
    robot = PiperRobot(config['robot'], sdk=sdk)
    robot.connect()
    sample = robot.read_sample()
    np.testing.assert_allclose(sample.joints, np.deg2rad(np.arange(1, 7)))
    np.testing.assert_allclose(sample.pose, [.1, .2, .3, 0, 0, np.pi / 2])
    assert sample.opening_m == .04 and sample.effort_nm == 1
    assert not any(c[0] in ('MotionCtrl_1', 'MotionCtrl_2', 'JointCtrl', 'EnableArm', 'GripperCtrl') for c in sdk.calls)
    robot.disconnect()


def test_explicit_enable_quantized_targets_and_gripper_force(config):
    sdk = FakeSDK()
    robot = PiperRobot(config['robot'], sdk=sdk)
    target = np.array([.1, .3, -.3, 0, 0, 0, 1], dtype=np.float32)
    with pytest.raises(HardwareError, match='Press E'):
        robot.send_target(target)
    robot.connect()
    robot.enable()
    command = robot.send_target(target)
    assert ('GripperCtrl', round(config['robot']['gripper_open_m'] * 1e6), 1000, 1, 0) in sdk.calls
    joint_command = [c for c in sdk.calls if c[0] == 'JointCtrl'][-1][1:]
    np.testing.assert_allclose(command.target[:6], np.deg2rad(np.asarray(joint_command) * .001), atol=1e-8)
    target[6] = 0
    robot.send_target(target)
    assert ('GripperCtrl', 0, 1000, 1, 0) in sdk.calls
    robot.hold()
    assert not robot.armed
    assert not any(c[0] == 'MotionCtrl_1' for c in sdk.calls)
    robot.disconnect()


@pytest.mark.parametrize('fault', ['stale', 'missing', 'status', 'gripper', 'joint_skew'])
def test_feedback_faults(config, fault):
    sdk = FakeSDK()
    robot = PiperRobot(config['robot'], sdk=sdk)
    if fault == 'stale':
        sdk.receive_times[0x2A5]['monotonic'] -= 1
    elif fault == 'missing':
        del sdk.receive_times[0x2A2]
    elif fault == 'status':
        sdk.status.err_code = 1
    elif fault == 'gripper':
        sdk.gripper.status_code = 0x44
    else:
        sdk.receive_times[0x2A8]['monotonic'] -= .08
    with pytest.raises(HardwareError):
        robot.read_sample()


def test_hold_on_stale_feedback_uses_stop_without_reset(config):
    sdk = FakeSDK()
    robot = PiperRobot(config['robot'], sdk=sdk)
    robot.connect()
    robot.enable()
    sdk.receive_times[0x2A5]['monotonic'] -= 1
    with pytest.raises(HardwareError):
        robot.hold()
    assert not robot.armed
    assert ('MotionCtrl_1', {'emergency_stop': 1}) in sdk.calls
    assert ('MotionCtrl_1', {'emergency_stop': 2}) not in sdk.calls


def test_arm_only_mode_never_commands_gripper(config):
    sdk = FakeSDK()
    sdk.gripper.grippers_angle = -1800
    sdk.gripper.status_code = 0
    robot = PiperRobot(config['robot'], sdk=sdk, control_gripper=False)
    robot.connect()
    robot.enable()
    robot.send_target([.1, .3, -.3, 0, 0, 0, 0])
    robot.hold()
    robot.disconnect()
    assert any(c[0] == 'JointCtrl' for c in sdk.calls)
    assert not any(c[0] == 'GripperCtrl' for c in sdk.calls)
    # Full collection still rejects invalid gripper geometry.
    with pytest.raises(HardwareError, match='Gripper opening'):
        PiperRobot(config['robot'], sdk=sdk).read_sample()


def test_return_reuses_enabled_can_mode_without_standby_transition(config):
    class DelayedModeSDK(FakeSDK):
        def __init__(self):
            super().__init__()
            self.status.mode_feed = 1
            self.standby_sent = False
            self.pending_old_feedback = 0

        def MotionCtrl_2(self, *args):
            super().MotionCtrl_2(*args)
            if args[0] == 0:
                self.standby_sent = True
            elif self.standby_sent:
                self.pending_old_feedback = 2

        def GetArmStatus(self):
            if self.pending_old_feedback:
                self.pending_old_feedback -= 1
                if self.pending_old_feedback == 0:
                    stale = NS(**vars(self.status))
                    stale.ctrl_mode = 0
                    return NS(time_stamp=time.time(), arm_status=stale)
            return super().GetArmStatus()

    sdk = DelayedModeSDK()
    robot = PiperRobot(config['robot'], sdk=sdk)
    robot.connect()
    try:
        robot.enable()
        robot.read_sample()
        robot.hold()  # N ends recording; firmware remains enabled in CAN mode.
        sdk.calls.clear()
        robot.enable()  # Automatic return reclaims software control.
        robot.read_sample()
        assert robot.armed
        assert not any(c[0] in ('EnableArm', 'MotionCtrl_2', 'MotionCtrl_1') for c in sdk.calls)
        assert any(c[0] == 'JointCtrl' for c in sdk.calls)
    finally:
        robot.disconnect()
