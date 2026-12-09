import time
import numpy as np
from .control import JointJog, CartesianJog, state_vector
from .types import Observation, HardwareError
from .policy_control import bounded_policy_target
from .teleop import Watchdog, MOTION_KEYS


class Recorder:
    def __init__(self, robot, cameras, writer, config):
        self.robot, self.cameras, self.writer, self.config = robot, cameras, writer, config
        self.episode = None
        self.rollout = None
        self.intervening = False
        self.recording = False
        self.recording_started_at = None
        self.returning = False
        self.last_result = None
        self.last_sample_time = None
        self.last_tick = None
        self.tick_index = 0
        if config['teleop']['mode'] == 'eef':
            from .kinematics import PiperKinematics
            kinematics = PiperKinematics(config['teleop'])
            kinematics.verify_sdk_model(config['robot']['dh_is_offset'])
            self.jog = CartesianJog(config['teleop'], kinematics)
        else:
            self.jog = JointJog(config['teleop'])
        self.watchdog = Watchdog(robot, config['teleop']['watchdog_s'])

    def connect(self):
        try:
            self.robot.connect()
            self.cameras.start()
            self.watchdog.start()
        except BaseException:
            self.close()
            raise

    def enable(self, keys):
        self._check_input_ready(keys)
        if not keys.focused or keys.held & MOTION_KEYS:
            raise ValueError('Focus the window, release movement keys, then press E')
        self.watchdog.check()
        with self.robot.control_lock:
            state = state_vector(self.robot.read_sample(), self.config['robot'])
            try:
                self.jog.bounded_hold(state)
            except HardwareError as error:
                # Keep the preview open and reject activation before any motor command.
                raise ValueError(str(error)) from error
            self.robot.enable(prepare_target=self.jog.bounded_hold)
            self.watchdog.beat()
            self.jog.reset(state_vector(self.robot.read_sample(), self.config['robot']))
            self.last_tick = None

    @staticmethod
    def _check_input_ready(keys):
        if not getattr(keys, 'input_ready', True) or not getattr(keys, 'input_neutral', True):
            raise ValueError('请连接手柄、聚焦窗口并松开摇杆和扳机，再使能或开始录制')

    @property
    def recording_elapsed_s(self):
        if not self.recording or self.recording_started_at is None:
            return 0.0
        return max(0.0, time.monotonic() - self.recording_started_at)

    def start(self, task, keys):
        self._check_input_ready(keys)
        if self.episode is not None:
            raise ValueError('Save or discard the previous episode first')
        if not self.robot.armed or not keys.focused:
            raise ValueError('Press E in the focused window, then press N')
        self.episode = self.writer.new_episode(task)
        if self.rollout is not None:
            self.rollout.reset()
            self.intervening = False
            self.episode.meta["policy_checkpoint"] = self.rollout.checkpoint
        if self.rollout is not None or getattr(keys, 'source_metadata', None):
            from .dataset_writer import atomic_json
            self.episode.meta['input_device'] = getattr(keys, 'source_metadata', None)
            atomic_json(self.episode.path / 'episode.json', self.episode.meta)
        self.last_result = None
        self.recording = True
        self.recording_started_at = time.monotonic()
        self.last_sample_time = None
        self.tick_index = 0

    def toggle_intervention(self):
        if self.rollout is None or not self.recording:
            return
        self.rollout.reset()
        self.intervening = not self.intervening

    def tick(self, keys, before_send=None):
        self.watchdog.beat()
        started = time.monotonic()
        dt = 1 / self.config['control_hz'] if self.last_tick is None else started - self.last_tick
        self.last_tick = started
        robot = self.robot.read_sample()
        state = state_vector(robot, self.config['robot'])
        due = self.recording and self.tick_index % (self.config['control_hz'] // self.config['fps']) == 0
        frames = self.cameras.sample(robot.timestamp, require_new=due)
        # Process releases/focus events that arrived during camera I/O before any command.
        if before_send:
            before_send()
        command = None
        if self.robot.armed and keys.focused:
            held = frozenset(keys.held)
            motion = getattr(keys, 'motion', None)
            motion = None if motion is None else motion.copy()
            # Solve outside the motion lock so the independent watchdog can stop the arm.
            analog = {} if motion is None else {'motion': motion}
            if motion is not None and getattr(keys, 'motion_frame', 'base') != 'base':
                analog['frame'] = keys.motion_frame
            manual = self.rollout is None or not self.recording or self.intervening
            intervention = self.recording and self.intervening
            generation = self.rollout.generation if self.rollout is not None else None
            if manual:
                target = self.jog.next(state, held, dt, self.robot.forward_position, **analog)
            else:
                previous = self.robot.last_command.target if self.robot.last_command else state
                desired = self.rollout.desired(state, frames, self.episode.meta["task"])
                if desired is None:
                    desired = self.jog.bounded_hold(state)
                    desired[6] = previous[6]
                target = bounded_policy_target(desired, state, previous, dt, self.config["teleop"],
                                               self.robot.forward_position)
            if before_send:
                before_send()
            with self.robot.control_lock:
                self.watchdog.check()
                if self.robot.armed and keys.focused:
                    if time.monotonic() - robot.timestamp > self.config['sync']['max_command_delay_s']:
                        raise HardwareError('Feedback is too old to label a new command')
                    analog_changed = motion is not None and not np.array_equal(np.sign(motion), np.sign(keys.motion))
                    mode_changed = self.rollout is not None and generation != self.rollout.generation
                    if mode_changed or (manual and ((held ^ keys.held) & MOTION_KEYS or analog_changed)):
                        if mode_changed:
                            intervention = False
                        # A direction was released/changed while IK was running: hold this tick.
                        target = self.jog.bounded_hold(state)
                        if self.robot.last_command is not None:
                            target[6] = self.robot.last_command.target[6]
                    command = self.robot.send_target(target)
                    self.jog.reset(command.target)
        if not keys.focused and (self.robot.armed or self.recording):
            self.halt('focus_lost')
        elif self.recording and not self.robot.armed:
            self.halt('control_disabled')
        observation = None
        if command is not None:
            if command.completed_timestamp - robot.timestamp > self.config['sync']['max_command_delay_s']:
                raise HardwareError('CAN command latency exceeds synchronization limit')
            observation = Observation(started, robot, frames, command.target.copy(), command.timestamp,
                                      command.completed_timestamp, state, intervention)
            if due and self.recording:
                if self.last_sample_time is not None:
                    dt_sample = started - self.last_sample_time
                    if not .5 / self.config['fps'] <= dt_sample <= self.config['sync']['max_sample_gap_s']:
                        raise HardwareError(f'Sampling interval out of range: {dt_sample:.3f}s')
                self.episode.append(observation)
                self.last_sample_time = started
        self.tick_index += 1
        return robot, frames, observation

    def stop(self, reason='operator'):
        self.recording = False
        self.recording_started_at = None
        self.intervening = False
        if self.rollout is not None:
            self.rollout.reset()
        if self.episode is not None:
            self.episode.stop(reason)

    def halt(self, reason='operator'):
        # Cancel motion before doing any disk I/O.
        try:
            self.robot.hold()
        finally:
            self.stop(reason)
            self.last_tick = None

    def save(self, success=True):
        if self.recording:
            raise ValueError('Press P before saving')
        if self.episode is None:
            raise ValueError('No pending episode')
        count = self.episode.count
        index = self.writer.save(self.episode.path, success)
        self.last_result = {'state': 'saved', 'index': index, 'frames': count}
        self.episode = None
        return index

    def queue_success(self):
        return self.queue_outcome(True)

    def queue_outcome(self, success):
        if self.recording or self.episode is None:
            raise ValueError('请先结束录制，再确认片段结果')
        count = self.episode.count
        queued = self.writer.queue_outcome(self.episode.path, success)
        self.last_result = {'state': 'queued', 'frames': count}
        self.episode = None
        return queued

    def flush_batch(self):
        result = self.writer.flush_batch()
        self.last_result = {'state': 'batch_saved', **result, 'frames': 0}
        return result

    def discard(self):
        if self.episode is None:
            raise ValueError('No pending episode')
        self.halt('discarded')
        if self.episode is not None:
            self.writer.discard(self.episode.path)
            self.last_result = {'state': 'discarded', 'frames': self.episode.count}
            self.episode = None

    def close(self):
        try:
            self.halt('session_closed')
        finally:
            self.watchdog.close()
            try:
                self.cameras.close()
            finally:
                try:
                    self.robot.disconnect()
                finally:
                    try:
                        if hasattr(self.jog, 'kinematics'):
                            self.jog.kinematics.close()
                    finally:
                        self.writer.close()
                        if self.rollout is not None:
                            self.rollout.close()
