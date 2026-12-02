"""Save an arm posture, return to it, then close the gripper."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import os
from pathlib import Path
import tempfile
import time
import numpy as np
from .control import JointJog, state_vector
from .dataset_writer import atomic_json, read_json
from .teleop import Watchdog
from .types import HardwareError

DEFAULT_POSE = Path(__file__).resolve().parents[1] / 'config/start_pose.json'


@contextmanager
def motion_session(config, mock=False):
    """Exclude concurrent collection/positioning commands on the same CAN port."""
    if mock:
        yield
        return
    name = config['robot']['can_name'].replace('/', '_')
    path = Path(tempfile.gettempdir()) / f'piper-pi05-{os.getuid()}-{name}.lock'
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise HardwareError('Another collection/go-start process owns this arm; close it first') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def validate_joints(joints, config):
    q = np.asarray(joints, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Pose must contain six finite joint angles in radians')
    JointJog(config['teleop']).validate_state(np.r_[q, 0.])
    return q


def check_workspace(robot, joints, config):
    position = np.asarray(robot.forward_position(joints))
    box = np.asarray(config['teleop']['workspace_m'])
    if (position.shape != (3,) or not np.isfinite(position).all() or
            np.any(position < box[:, 0]) or np.any(position > box[:, 1])):
        raise HardwareError('Return path exceeds configured Cartesian workspace')


def save_pose(robot, config, path=DEFAULT_POSE, *, mock=False):
    samples = []
    for _ in range(10):
        samples.append(validate_joints(robot.read_sample().joints, config))
        time.sleep(.03)
    if np.max(np.ptp(samples, axis=0)) > np.deg2rad(.2):
        raise HardwareError('Arm is moving; stop before saving its start pose')
    q = samples[-1]
    check_workspace(robot, q, config)
    value = {'version': 1, 'source': 'mock' if mock else 'hardware',
             'captured_at': datetime.now().astimezone().isoformat(),
             'can_name': config['robot']['can_name'],
             'dh_is_offset': config['robot']['dh_is_offset'],
             'joints_rad': q.tolist(), 'joints_deg': np.rad2deg(q).tolist(),
             'gripper': 'closed'}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)
    return value


def load_pose(path, config, *, mock=False):
    value = read_json(path)
    if value.get('version') != 1 or value.get('gripper') not in ('unchanged', 'closed'):
        raise ValueError('Unsupported start-pose format')
    if value.get('source') not in ('mock', 'hardware') or (not mock and value['source'] != 'hardware'):
        raise ValueError('A mock pose cannot be used to move hardware')
    for key in ('can_name', 'dh_is_offset'):
        if value.get(key) != config['robot'][key]:
            raise ValueError(f'Start pose does not match robot.{key}')
    target = validate_joints(value.get('joints_rad'), config)
    return target, value.get('initial_recovery')


def return_to_pose(robot, config, target, *, timeout=60., recovery=None, on_step=None):
    target = validate_joints(target, config)
    if not np.isfinite(timeout) or not 1 <= timeout <= 180:
        raise ValueError('Return timeout must be within 1..180 seconds')
    began = time.monotonic()
    measured = robot.read_sample().joints
    upper = config['teleop']['joint_limits_rad'][4][1]
    if measured[4] > upper + 1e-4 and recovery is not None:
        # The saved operator authorization applies only to q5 and this measured
        # upper boundary. Never generalize it to other joints or larger excursions.
        if (recovery.get('joint_index') != 4 or
                recovery.get('limit_upper_rad') != upper or
                not upper < recovery.get('max_start_rad', 0) <= np.deg2rad(71.138) + 1e-9):
            raise ValueError('Invalid q5 recovery authorization')
        recovery_target = measured.copy()
        recovery_target[4] = target[4]
        if target[4] > np.deg2rad(69.5) + 1e-8:
            raise ValueError('Authorized q5 recovery requires a target at or below 69.5 degrees')
        print('Recovering q5 inward first; other joint targets held.', flush=True)
        _return_segment(robot, config, recovery_target, timeout=timeout,
                        recovery_ceiling=recovery['max_start_rad'], on_step=on_step)
        remaining = timeout - (time.monotonic() - began)
        if remaining < 1:
            raise HardwareError('Timed out after q5 recovery; motion stopped')
        result = _return_segment(robot, config, target, timeout=remaining, on_step=on_step)
        result['elapsed_s'] = time.monotonic() - began
        result['q5_recovery'] = True
        return result
    return _return_segment(robot, config, target, timeout=timeout, on_step=on_step)


def _return_segment(robot, config, target, *, timeout, recovery_ceiling=None, on_step=None):
    """Bounded joint interpolation; completion requires settled measured feedback."""
    if not np.isfinite(timeout) or not 1 <= timeout <= 180:
        raise ValueError('Return timeout must be within 1..180 seconds')
    target = validate_joints(target, config)
    recovery_config = config
    if recovery_ceiling is not None:
        import copy
        recovery_config = copy.deepcopy(config)
        recovery_config['teleop']['joint_limits_rad'][4][1] = recovery_ceiling

    def check_measured(q):
        nonlocal recovery_ceiling
        q = validate_joints(q, recovery_config)
        if recovery_ceiling is not None:
            # The permitted measured envelope can only shrink toward the original
            # limit. Encoder noise uses the existing 1e-4 rad validation tolerance.
            recovery_ceiling = max(config['teleop']['joint_limits_rad'][4][1],
                                   min(recovery_ceiling, float(q[4])))
            recovery_config['teleop']['joint_limits_rad'][4][1] = recovery_ceiling
        return q

    start = check_measured(robot.read_sample().joints)
    if recovery_ceiling is not None:
        frozen = [0, 1, 2, 3, 5]
        if not np.allclose(target[frozen], start[frozen], atol=1e-4, rtol=0):
            raise HardwareError('q5 recovery must hold all other joint targets')
    # Preflight the straight joint-space route before any enable/motion command.
    count = max(2, int(np.ceil(np.max(np.abs(target - start)) / .005)) + 1)
    for q in np.linspace(start, target, count):
        if on_step:
            on_step()
        check_workspace(robot, q, config)
    watchdog = Watchdog(robot, config['teleop']['watchdog_s'])
    try:
        robot.enable()
        activated = check_measured(robot.read_sample().joints)
        if recovery_ceiling is not None:
            inward_target = target[4]
            target = activated.copy()
            target[4] = inward_target
        start = activated
        # Activation can change the measured position; check that route as well.
        for q in np.linspace(start, target, count):
            if on_step:
                on_step()
            check_workspace(robot, q, config)
        delta = target - start
        distance = float(np.max(np.abs(delta)))
        direction = delta / distance if distance else np.zeros(6)
        active = np.abs(direction) > 1e-9
        lead = config['teleop']['max_target_lead_rad']
        speed = min(.15, config['teleop']['joint_speed_rad_s'])
        acceleration = .3
        progress = velocity = 0.
        began = deadline = time.monotonic()
        last = began - 1 / config['control_hz']
        settled_at = None
        watchdog.beat()
        watchdog.start()
        while True:
            if on_step:
                on_step()
            now = time.monotonic()
            if now - began > timeout:
                raise HardwareError('Timed out returning to start pose; motion stopped')
            watchdog.beat()
            dt = min(max(now - last, 1e-6), .05)
            last = now
            sample = robot.read_sample()
            measured = check_measured(sample.joints)
            check_workspace(robot, measured, config)
            error = float(np.max(np.abs(measured - target)))
            limits = np.asarray(config['teleop']['joint_limits_rad'])
            within_limits = np.all(measured >= limits[:, 0] - 1e-4) and np.all(measured <= limits[:, 1] + 1e-4)
            if progress >= distance - 1e-7 and error <= np.deg2rad(.5) and within_limits:
                settled_at = settled_at if settled_at is not None else now
                if now - settled_at >= .3:
                    return {'joints_deg': np.rad2deg(measured).tolist(),
                            'max_error_deg': float(np.rad2deg(error)), 'elapsed_s': now - began}
            else:
                settled_at = None
            velocity = min(speed, velocity + acceleration * dt,
                           np.sqrt(2 * acceleration * max(0., distance - progress)))
            proposed = min(distance, progress + velocity * dt)
            if np.any(active):
                projected = (measured[active] - start[active]) / direction[active]
                permitted = float(np.min(projected + lead / np.abs(direction[active])))
                if permitted < progress - 2e-5:
                    raise HardwareError('Arm moved away from the bounded return path')
                proposed = max(progress, min(proposed, permitted))
            q = start + direction * proposed
            validate_joints(q, recovery_config)
            if recovery_ceiling is not None and q[4] > measured[4] + 1e-4:
                raise HardwareError('q5 recovery may only command inward motion')
            check_workspace(robot, q, config)
            with robot.control_lock:
                watchdog.check()
                if not robot.armed:
                    raise HardwareError('Arm was stopped during return')
                if time.monotonic() - sample.timestamp > config['sync']['max_command_delay_s']:
                    raise HardwareError('Feedback became stale before return command')
                robot.send_target(np.r_[q, 0.])
            progress = proposed
            deadline = max(deadline + 1 / config['control_hz'], time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))
    finally:
        try:
            robot.hold()
        finally:
            watchdog.close()


def close_gripper(robot, config, *, timeout=10., on_step=None):
    """Close to the configured zero after arm positioning, without re-zeroing encoders."""
    previous_mode = robot.control_gripper
    watchdog = Watchdog(robot, config['teleop']['watchdog_s'])
    complete = False
    robot.control_gripper = True
    try:
        if on_step:
            on_step()
        robot.enable()
        target = state_vector(robot.read_sample(), config['robot'])
        began = last = time.monotonic()
        settled = None
        watchdog.beat()
        watchdog.start()
        while time.monotonic() - began < timeout:
            if on_step:
                on_step()
            watchdog.beat()
            now = time.monotonic()
            dt = min(now - last, .05)
            last = now
            sample = robot.read_sample()
            measured = state_vector(sample, config['robot'])
            if np.max(np.abs(measured[:6] - target[:6])) > config['teleop']['max_target_lead_rad']:
                raise HardwareError('Arm moved while closing the gripper')
            # Limit closing speed and keep the target within 5% of measured travel.
            if measured[6] - target[6] > .05 + 1e-4:
                raise HardwareError('Gripper moved away from the closing target')
            target[6] = max(0., target[6] - config['teleop']['gripper_speed_s'] * dt,
                            measured[6] - .05)
            with robot.control_lock:
                watchdog.check()
                if not robot.armed:
                    raise HardwareError('Gripper closure was stopped')
                if time.monotonic() - sample.timestamp > config['sync']['max_command_delay_s']:
                    raise HardwareError('Feedback became stale while closing gripper')
                robot.send_target(target)
            if target[6] <= 1e-6 and abs(sample.opening_m - config['robot']['gripper_closed_m']) <= .001:
                settled = settled if settled is not None else now
                if now - settled >= .3:
                    complete = True
                    return {'target_mm': config['robot']['gripper_closed_m'] * 1000,
                            'opening_mm': sample.opening_m * 1000, 'elapsed_s': now - began}
            else:
                settled = None
            time.sleep(1 / config['control_hz'])
        raise HardwareError('Gripper closure timed out; check for an object between the fingers')
    finally:
        try:
            try:
                if not complete and robot.armed:
                    # Cancel further closing on interruption or a blocked gripper.
                    robot.send_target(state_vector(robot.read_sample(), config['robot']))
            finally:
                robot.hold()
        finally:
            watchdog.close()
            robot.control_gripper = previous_mode


def return_to_start(robot, config, target, recovery=None, *, timeout=60., on_step=None):
    """Shared by go_start.sh and the collection window; uses the existing CAN owner."""
    previous_mode = robot.control_gripper
    robot.control_gripper = False
    try:
        result = return_to_pose(robot, config, target, timeout=timeout, recovery=recovery, on_step=on_step)
        result['gripper'] = close_gripper(robot, config, on_step=on_step)
        return result
    finally:
        robot.control_gripper = previous_mode


def pose_command(args, config):
    from .robot import PiperRobot
    from .mock_hardware import MockRobot
    robot = MockRobot(config['robot'], control_gripper=False) if args.mock else PiperRobot(config['robot'], control_gripper=False)
    # A mock snapshot must never overwrite the actual saved hardware posture.
    path = args.pose or (DEFAULT_POSE.with_name('start_pose.mock.json') if args.mock else DEFAULT_POSE)
    pose = load_pose(path, config, mock=args.mock) if args.command == 'go-start' else None
    try:
        robot.connect()
        if args.command == 'save-start':
            result = save_pose(robot, config, path, mock=args.mock)
            print(f'Saved start pose: {path}', flush=True)
        else:
            print(f'Returning to {path}, then closing gripper to zero. Ctrl+C stops motion.', flush=True)
            target, recovery = pose
            result = return_to_start(robot, config, target, recovery, timeout=args.timeout)
            print('Start pose reached; gripper closed. Arm holds position.', flush=True)
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        robot.disconnect()
