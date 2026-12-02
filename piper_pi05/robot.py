"""Piper SDK 0.6.1 adapter; no activation or motion on connect."""
import threading
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from .pose_utils import sdk_pose_to_si
from .types import RobotSample, HardwareError, Command
from .control import state_vector, quantize_target, vector7


FEEDBACK_IDS = tuple(range(0x2A1, 0x2A9))
DRIVER_IDS = tuple(range(0x261, 0x267))


def _cache_sdk_fk(fk):
    """Reuse exact FK results for this SDK instance's fixed DH parameters.

    SDK 0.6.1 computes feedback and command FK for every decoded CAN frame,
    even when neither joint vector changed. Keep its update calls intact;
    only avoid repeating the same deterministic calculation.
    """
    calculate = fk.CalFK

    @lru_cache(maxsize=16)
    def solve(joints):
        return tuple(tuple(link) for link in calculate(joints))

    def cal_fk(joints):
        # GetFK exposes mutable lists: never expose the cached storage itself.
        return [list(link) for link in solve(tuple(joints))]

    fk.CalFK = cal_fk


def timestamped_sdk(can_name, dh_is_offset):
    from piper_sdk import C_PiperInterface_V2

    class TimestampedPiper(C_PiperInterface_V2):
        def __init__(self, *args, **kwargs):
            self.snapshot_lock = threading.RLock()
            self.receive_times = {}
            super().__init__(*args, **kwargs)
            _cache_sdk_fk(self._C_PiperInterface_V2__piper_fk)

        def ParseCANFrame(self, message):
            with self.snapshot_lock:
                super().ParseCANFrame(message)
                if message.arbitration_id in FEEDBACK_IDS + DRIVER_IDS:
                    self.receive_times[message.arbitration_id] = {
                        "monotonic": time.monotonic(),
                        "socketcan_realtime": message.timestamp,
                    }

    return TimestampedPiper(can_name, dh_is_offset=dh_is_offset)


class PiperRobot:
    def __init__(self, config, *, sdk=None, control_gripper=True):
        self.config = config
        self.control_gripper = control_gripper
        self.sdk = sdk
        self.connected = False
        self.armed = False
        self.firmware = None
        self.last_command = None
        self.control_lock = threading.RLock()
        self.fk = None
        self.enabled_at = None

    def connect(self):
        if self.sdk is None:
            name = self.config["can_name"]
            if not Path(f"/sys/class/net/{name}").exists():
                raise HardwareError(f"CAN interface {name} is absent; device configuration was not changed")
            self.sdk = timestamped_sdk(name, self.config["dh_is_offset"])
            # SDK 0.6.1 logs failed writes but returns None. Propagate actual CAN failures.
            port = self.sdk._C_PiperInterface_V2__arm_can
            original_bus_send = port.bus.send
            def bounded_bus_send(message, timeout=None):
                return original_bus_send(message, timeout=.02 if timeout is None else min(timeout, .02))
            port.bus.send = bounded_bus_send
            original_send = port.SendCanMessage
            def checked_send(arbitration_id, data):
                result = original_send(arbitration_id, data)
                if result != port.CAN_STATUS.SEND_MESSAGE_SUCCESS:
                    raise HardwareError(f'CAN send failed: {arbitration_id:#x}: {result}')
                return result
            port.SendCanMessage = checked_send
            from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
            self.fk = C_PiperForwardKinematics(self.config['dh_is_offset'])
        try:
            self.sdk.SetSDKGripperRangeParam(self.config['gripper_closed_m'], self.config['gripper_open_m'])
            self.sdk.EnableFkCal()
            self.sdk.ConnectPort(piper_init=False)
            self.connected = True
            # Firmware metadata query only; no EnableArm, MotionCtrl_2 or GripperCtrl.
            self.sdk.SearchPiperFirmwareVersion()
            deadline = time.monotonic() + self.config["connect_timeout_s"]
            last_error = None
            while time.monotonic() < deadline:
                try:
                    self.read_sample()
                    firmware = self.sdk.GetPiperFirmwareVersion()
                    if isinstance(firmware, str):
                        self.firmware = firmware
                        return
                    last_error = HardwareError("Firmware query has not returned")
                except HardwareError as error:
                    last_error = error
                time.sleep(0.02)
            # Valid feedback may be used read-only even without a firmware response.
            self.read_sample()
            if last_error:
                self.firmware = None
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self):
        try:
            self.hold()
        finally:
            if self.sdk is not None and self.connected:
                self.sdk.DisconnectPort()
                # 0.6.1 DisconnectPort leaves its monitor running. Stop that daemon too.
                event = getattr(self.sdk, "_C_PiperInterface_V2__can_monitor_stop_event", None)
                if event is not None:
                    event.set()
                counter = getattr(self.sdk, "_C_PiperInterface_V2__fps_counter", None)
                if counter is not None:
                    counter.stop()
                for name in ("__can_deal_th", "__can_monitor_th"):
                    thread = getattr(self.sdk, "_C_PiperInterface_V2" + name, None)
                    if thread is not None:
                        thread.join(timeout=1)
                self.connected = False

    def _feedback_times(self):
        stamps = self.sdk.receive_times
        now = time.monotonic()
        missing = [hex(i) for i in FEEDBACK_IDS if i not in stamps]
        if missing:
            raise HardwareError(f"Missing CAN feedback: {missing}")
        ages = [now - stamps[i]["monotonic"] for i in FEEDBACK_IDS]
        if max(ages) > self.config["feedback_timeout_s"]:
            raise HardwareError(f"Stale CAN feedback: maximum age {max(ages):.3f}s")
        return {hex(i): dict(stamps[i]) for i in FEEDBACK_IDS}

    @staticmethod
    def _status(message):
        s = message.arm_status
        return {name: int(getattr(s, name)) for name in
                ("ctrl_mode", "arm_status", "mode_feed", "teach_status", "motion_status", "err_code")}

    def read_sample(self):
        with self.sdk.snapshot_lock:
            stamps = self._feedback_times()
            status_message = self.sdk.GetArmStatus()
            status = self._status(status_message)
            if status["err_code"] or status["arm_status"] != 0:
                raise HardwareError(f"Abnormal arm status: {status}")
            jm = self.sdk.GetArmJointMsgs()
            pm = self.sdk.GetArmEndPoseMsgs()
            gm = self.sdk.GetArmGripperMsgs()
            joints_raw = [getattr(jm.joint_state, f"joint_{i}") for i in range(1, 7)]
            pose_raw = [getattr(pm.end_pose, f"{name}_axis") for name in ("X", "Y", "Z", "RX", "RY", "RZ")]
            g = gm.gripper_state
            if g.status_code & 0x3F:
                raise HardwareError(f"Gripper fault: {g.status_code:#x}")
            fk_raw = np.asarray(self.sdk.GetFK("feedback"), dtype=float)[-1]
            pose = sdk_pose_to_si(pose_raw)
            fk_pose = sdk_pose_to_si(fk_raw, position_scale=1e-3, angle_scale=1)
            if self.config["pose_source"] == "sdk_fk":
                pose = fk_pose
                pose_ids = (0x2A5, 0x2A6, 0x2A7)
            elif self.config["pose_source"] == "sdk_end_pose":
                pose_ids = (0x2A2, 0x2A3, 0x2A4)
            else:
                raise ValueError("pose_source must be sdk_end_pose or sdk_fk")
            pose_times = [stamps[hex(i)]["monotonic"] for i in pose_ids]
            if max(pose_times) - min(pose_times) > 0.05:
                raise HardwareError("Pose CAN components are more than 50 ms apart")
            opening, effort = g.grippers_angle * 1e-6, g.grippers_effort * 1e-3
            if self.control_gripper and not -0.001 <= opening <= self.config["gripper_open_m"] + 0.005:
                raise HardwareError(f"Gripper opening is outside configured geometry: {opening}")
            raw = {
                "joint_millidegrees": joints_raw, "pose_micrometres_millidegrees": pose_raw,
                "gripper_micrometres": g.grippers_angle, "gripper_millinewton_metres": g.grippers_effort,
                "gripper_status_code": g.status_code, "gripper_enabled": bool(g.status_code & 0x40),
                "sdk_timestamps": {"joints": jm.time_stamp, "pose": pm.time_stamp,
                                   "gripper": gm.time_stamp, "status": status_message.time_stamp},
                "can_timestamps": stamps, "fk_pose_si": fk_pose.tolist(),
                "fk_raw_mm_degrees": fk_raw.tolist(), "firmware": self.firmware,
            }
            state_times = [stamps[hex(i)]['monotonic'] for i in (0x2A5, 0x2A6, 0x2A7, 0x2A8)]
            if max(state_times) - min(state_times) > 0.05:
                raise HardwareError('Joint/gripper CAN components are more than 50 ms apart')
            if self.armed:
                if status['ctrl_mode'] != 1:
                    raise HardwareError('Arm left CAN command mode')
                self._check_drivers()
                if self.control_gripper and self.enabled_at is not None and time.monotonic() - self.enabled_at > .5 and not raw['gripper_enabled']:
                    raise HardwareError('Gripper enable feedback missing')
            return RobotSample(max(state_times), pose, np.deg2rad(np.array(joints_raw) * 0.001),
                               opening, effort, status, raw)

    def get_joint_positions(self):
        return self.read_sample().joints

    def get_ee_pose(self):
        return self.read_sample().pose

    def get_gripper_state(self):
        s = self.read_sample()
        return {"opening_m": s.opening_m, "effort_nm": s.effort_nm,
                "enabled": s.raw["gripper_enabled"], "timestamp": s.timestamp}

    def get_robot_status(self):
        return {**self.read_sample().status, 'firmware': self.firmware, 'armed': self.armed}

    def forward_position(self, joints):
        # SDK CalFK consumes radians and returns mm/degrees.
        if self.fk is None:
            raise HardwareError('SDK forward kinematics is unavailable')
        return np.asarray(self.fk.CalFK(list(joints))[-1][:3]) * .001

    def _check_drivers(self):
        now = time.monotonic()
        if any(i not in self.sdk.receive_times or now - self.sdk.receive_times[i]['monotonic'] > self.config['feedback_timeout_s']
               for i in DRIVER_IDS):
            raise HardwareError('Missing or stale motor-enable feedback')
        if not all(self.sdk.GetArmEnableStatus()):
            raise HardwareError('One or more arm motors are disabled')

    def _command_state(self, sample):
        # Arm-only positioning never converts or commands gripper feedback.
        if not self.control_gripper:
            return vector7(np.r_[sample.joints, 0.])
        return state_vector(sample, self.config)

    def enable(self, *, prepare_target=None):
        """Called by explicit operator enable or the go-start command."""
        with self.control_lock:
            if self.armed:
                return
            sample = self.read_sample()
            state = self._command_state(sample)
            if prepare_target is not None:
                state = prepare_target(state)
            joints, _, _ = quantize_target(state, self.config)
            try:
                # Ending a recording only releases software control; motors stay
                # enabled in CAN/MOVE_J. Reuse that healthy mode for return/close
                # instead of cycling through standby and racing delayed feedback.
                reuse_can_mode = False
                if sample.status['ctrl_mode'] == 1 and sample.status['mode_feed'] == 1:
                    try:
                        self._check_drivers()
                        reuse_can_mode = True
                    except HardwareError:
                        # Disabled or stale driver feedback still requires the
                        # normal activation sequence and its feedback checks.
                        pass
                if reuse_can_mode:
                    self.armed = True
                    self.enabled_at = time.monotonic()
                    return self.send_target(state)
                # Preload measured position in standby before enabling CAN control.
                self.sdk.MotionCtrl_2(0x00, 0x01, self.config['speed_percent'])
                self.sdk.JointCtrl(*map(int, joints))
                self.sdk.EnableArm(7)
                deadline = time.monotonic() + self.config['connect_timeout_s']
                while True:
                    try:
                        self._check_drivers()
                        break
                    except HardwareError:
                        if time.monotonic() >= deadline:
                            raise HardwareError('Arm enable feedback timed out')
                        time.sleep(.02)
                # Motor activation may take time; refresh position before switching modes.
                state = self._command_state(self.read_sample())
                if prepare_target is not None:
                    state = prepare_target(state)
                joints, _, _ = quantize_target(state, self.config)
                self.sdk.JointCtrl(*map(int, joints))
                mode_started = time.monotonic()
                self.sdk.MotionCtrl_2(0x01, 0x01, self.config['speed_percent'])
                deadline = mode_started + self.config['connect_timeout_s']
                while True:
                    sample = self.read_sample()
                    if (sample.status['ctrl_mode'] == 1 and
                            self.sdk.receive_times[0x2A1]['monotonic'] >= mode_started):
                        break
                    if time.monotonic() >= deadline:
                        raise HardwareError('CAN control-mode feedback timed out')
                    time.sleep(.01)
                self.armed = True
                self.enabled_at = time.monotonic()
                state = self._command_state(sample)
                if prepare_target is not None:
                    state = prepare_target(state)
                return self.send_target(state)
            except BaseException:
                self.armed = False
                self.sdk.MotionCtrl_1(emergency_stop=0x01)
                raise

    def send_target(self, target):
        with self.control_lock:
            if not self.armed:
                raise HardwareError('Press E locally to enable the arm')
            vector7(target)
            joints, opening, actual = quantize_target(target, self.config)
            started = time.monotonic()
            self.sdk.JointCtrl(*map(int, joints))
            if self.control_gripper:
                self.sdk.GripperCtrl(opening, round(self.config['gripper_effort_nm'] * 1000), 0x01, 0)
            command = Command(actual, started, time.monotonic())
            self.last_command = command
            return command

    def hold(self):
        """Cancel queued joint motion once; preserve the commanded grasp and torque."""
        with self.control_lock:
            if not self.armed:
                return
            try:
                sample = self.read_sample()
                target = self._command_state(sample)
                if self.last_command is not None:
                    target[6] = self.last_command.target[6]
                self.send_target(target)
            except BaseException:
                # No fresh pose: use firmware stop, never send ResetPiper/resume.
                self.sdk.MotionCtrl_1(emergency_stop=0x01)
                raise
            finally:
                self.armed = False
