"""Shared joint-absolute contract with bounded joint and Cartesian keyboard jog."""
import numpy as np
from .types import HardwareError

JOINT_NAMES = [f'q{i}' for i in range(1, 7)] + ['gripper']
KEY_PAIRS = [('w', 's'), ('a', 'd'), ('r', 'f'), ('i', 'k'), ('j', 'l'), ('u', 'o')]
EEF_KEY_PAIRS = [('w', 's'), ('a', 'd'), ('y', 'h'), ('u', 'o'), ('k', 'i'), ('j', 'l')]


def jog_input(held, pairs, motion=None):
    if motion is None:
        return np.array([int(a in held) - int(b in held) for a, b in pairs] +
                        [int('x' in held) - int('z' in held)], dtype=float)
    values = np.asarray(motion, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise HardwareError('Invalid analog motion input')
    return values.copy()


def vector7(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (7,) or not np.isfinite(value).all() or not 0 <= value[6] <= 1:
        raise HardwareError('Expected finite float32 [q1..q6 radians, gripper in 0..1]')
    return value


def state_vector(sample, robot_config):
    r = robot_config
    opening = (sample.opening_m - r['gripper_closed_m']) / (r['gripper_open_m'] - r['gripper_closed_m'])
    if not -.02 <= opening <= 1.02:
        raise HardwareError('Gripper feedback outside calibrated endpoints')
    return vector7(np.r_[sample.joints, np.clip(opening, 0, 1)])


def quantize_target(target, r):
    target = vector7(target)
    joints = np.rint(np.rad2deg(target[:6].astype(float)) * 1000).astype(int)
    opening = round((r['gripper_closed_m'] + float(target[6]) * (r['gripper_open_m'] - r['gripper_closed_m'])) * 1e6)
    actual = np.r_[np.deg2rad(joints * .001),
                   (opening * 1e-6 - r['gripper_closed_m']) / (r['gripper_open_m'] - r['gripper_closed_m'])]
    return joints, opening, vector7(actual)


class JointJog:
    def __init__(self, config):
        self.config = config
        self.limits = np.asarray(config['joint_limits_rad'])
        self.target = None

    def reset(self, state):
        self.target = vector7(state).copy()
        self.target[:6] = np.clip(self.target[:6], self.limits[:, 0], self.limits[:, 1])

    def bounded_hold(self, state):
        state = vector7(state)
        target = state.copy()
        target[:6] = np.clip(state[:6], self.limits[:, 0], self.limits[:, 1])
        if np.any(np.abs(target[:6] - state[:6]) > self.config['max_target_lead_rad']):
            raise HardwareError('No valid command within the measured-position tracking bound')
        return target

    def validate_state(self, state):
        state = vector7(state)
        invalid = np.flatnonzero((state[:6] < self.limits[:, 0] - 1e-4) |
                                 (state[:6] > self.limits[:, 1] + 1e-4))
        if invalid.size:
            details = ', '.join(f'q{i+1}={np.rad2deg(state[i]):+.2f}deg' for i in invalid)
            raise HardwareError(f'Measured joints outside configured limits: {details}')
        return state

    def next(self, state, held, dt, fk=None, *, motion=None):
        state = vector7(state)
        hold = self.bounded_hold(state)
        if not 0 < dt <= self.config['watchdog_s']:
            raise HardwareError('Control interval exceeds watchdog')
        if self.target is None:
            self.reset(state)
        inputs = jog_input(held, KEY_PAIRS, motion)
        direction = inputs[:6]
        # Cap elapsed time so a delayed loop never creates a large catch-up move.
        step = min(dt, .05) * self.config['joint_speed_rad_s']
        q = self.target[:6] + direction * step
        lead = self.config['max_target_lead_rad']
        q = np.clip(q, state[:6] - lead, state[:6] + lead)
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        # Released axes hold measured position, without continuing a queued jog.
        q = np.where(direction == 0, hold[:6], q)
        g_direction = inputs[6]
        g = np.clip(self.target[6] + g_direction * min(dt, .05) * self.config['gripper_speed_s'], 0, 1)
        if fk is not None:
            position = np.asarray(fk(q))[:3]
            box = np.asarray(self.config['workspace_m'])
            if not np.isfinite(position).all() or np.any(position < box[:, 0]) or np.any(position > box[:, 1]):
                raise HardwareError('Target exceeds configured Cartesian workspace')
        self.target = vector7(np.r_[q, g])
        return self.target.copy()


class CartesianJog(JointJog):
    """Base-frame XYZ and rotation increments, solved to bounded absolute joint targets."""
    def __init__(self, config, kinematics):
        super().__init__(config)
        self.kinematics = kinematics
        self.status = 'EEF ready'
        self.step_scale = 0.0
        self.direction = np.zeros(6)
        self.input_frame = 'base'

    def next(self, state, held, dt, fk=None, *, motion=None, frame='base'):
        import time
        from scipy.spatial.transform import Rotation
        if frame not in ('base', 'tool'):
            raise HardwareError('Unknown Cartesian input frame')
        state = vector7(state)
        bounded_state = self.bounded_hold(state)
        if not 0 < dt <= self.config['watchdog_s']:
            raise HardwareError('Control interval exceeds watchdog')
        if self.target is None:
            self.reset(state)
        dt = min(dt, .05)
        inputs = jog_input(held, EEF_KEY_PAIRS, motion)
        direction = inputs[:6]
        for part in (direction[:3], direction[3:]):
            part /= max(1., np.linalg.norm(part))
        grip_direction = inputs[6]
        grip = np.clip(self.target[6] + grip_direction * dt * self.config['gripper_speed_s'], 0, 1)
        hold = vector7(np.r_[bounded_state[:6], grip])
        self.step_scale = 0.0
        if not np.any(direction):
            self.direction = direction
            self.status = 'EEF hold'
            self.target = hold
            return hold.copy()
        lead = self.config['max_target_lead_rad']
        # Integrate held inputs from the last commanded pose, rather than losing
        # each increment to feedback lag. Rebase on input changes so released
        # Cartesian axes cannot keep following an old target ahead of feedback.
        # Analog magnitude changes every poll; rebasing on each change destroys
        # continuous motion under feedback lag. Rebase on release/reversal only.
        changed = (not np.array_equal(direction, self.direction) if motion is None else
                   not np.array_equal(np.sign(direction), np.sign(self.direction)))
        if (changed or frame != self.input_frame or
                np.any(np.abs(self.target[:6] - state[:6]) > lead + 2e-5)):
            self.target[:6] = bounded_state[:6]
        self.direction = direction
        self.input_frame = frame
        current = self.kinematics.forward(self.target[:6])
        step = self.config['joint_speed_rad_s'] * dt
        lower = np.maximum.reduce([self.limits[:, 0], state[:6] - lead, self.target[:6] - step])
        upper = np.minimum.reduce([self.limits[:, 1], state[:6] + lead, self.target[:6] + step])
        box = np.asarray(self.config['workspace_m'])
        started = time.monotonic()
        for scale in (1., .5, .25, .125):
            if time.monotonic() - started >= self.config['ik']['budget_s']:
                break
            translation = direction[:3] * self.config['translation_speed_m_s'] * dt * scale
            rotation = direction[3:] * self.config['rotation_speed_rad_s'] * dt * scale
            if frame == 'tool':
                from ._vendor.gamepad_piper import integrate_tool_pose
                desired = integrate_tool_pose(current, translation, rotation)
            else:
                desired = current.copy()
                desired[:3, 3] += translation
                desired[:3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ current[:3, :3]
            if np.any(desired[:3, 3] < box[:, 0]) or np.any(desired[:3, 3] > box[:, 1]):
                continue
            solution = self.kinematics.solve(desired, self.target[:6], lower, upper)
            if solution is None:
                continue
            # Validate again at the control boundary, independently of the solver backend.
            solution = np.asarray(solution, dtype=float)
            if (solution.shape != (6,) or not np.isfinite(solution).all() or
                    np.any(solution < lower - 1e-9) or np.any(solution > upper + 1e-9)):
                continue
            actual = self.kinematics.forward(solution)
            if (np.linalg.norm(actual[:3, 3] - desired[:3, 3]) > self.config['ik']['position_tolerance_m'] or
                    Rotation.from_matrix(actual[:3, :3] @ desired[:3, :3].T).magnitude() > self.config['ik']['rotation_tolerance_rad']):
                continue
            if time.monotonic() - started > self.config['ik']['budget_s']:
                break
            if fk is not None:
                flange = np.asarray(fk(solution))[:3]
                if not np.isfinite(flange).all() or np.any(flange < box[:, 0]) or np.any(flange > box[:, 1]):
                    continue
            self.step_scale = scale
            frame_label = 'tool_frame' if frame == 'tool' else 'base_link'
            self.status = f'EEF | step {scale:g} | {self.kinematics.tip} in {frame_label}'
            self.target = vector7(np.r_[solution, grip])
            return self.target.copy()
        # Keep a valid bounded target on transient IK failure or tracking-limit
        # saturation. Retracting to measured position here creates stop/go pulses.
        self.status = 'IK blocked: reach/tracking/limit/time budget; holding bounded target'
        bounded = np.clip(self.target[:6], np.maximum(self.limits[:, 0], state[:6] - lead),
                          np.minimum(self.limits[:, 1], state[:6] + lead))
        self.target = vector7(np.r_[bounded, grip])
        return self.target.copy()
