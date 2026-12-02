import copy
import numpy as np
import pytest
from piper_pi05.mock_hardware import MockRobot
from piper_pi05.start_pose import save_pose, load_pose, return_to_pose, motion_session
from piper_pi05.types import HardwareError


def test_save_load_is_passive_and_rejects_mock_for_hardware(config, tmp_path):
    robot = MockRobot(config['robot'])
    path = tmp_path / 'pose.json'
    save_pose(robot, config, path, mock=True)
    assert not robot.commands and not robot.armed
    np.testing.assert_allclose(load_pose(path, config, mock=True)[0], robot.joints)
    with pytest.raises(ValueError, match='mock pose'):
        load_pose(path, config)
    other = copy.deepcopy(config)
    other['robot']['can_name'] = 'can9'
    with pytest.raises(ValueError, match='can_name'):
        load_pose(path, other, mock=True)


def test_return_measured_settling_speed_and_hold(config):
    robot = MockRobot(config['robot'], control_gripper=False)
    opening = robot.opening
    target = robot.joints.copy()
    target[0] += .08
    result = return_to_pose(robot, config, target, timeout=5)
    assert result['max_error_deg'] <= .5
    assert not robot.armed and robot.holds == 1
    assert robot.opening == opening
    np.testing.assert_allclose(robot.joints, target, atol=np.deg2rad(.5))
    commands = robot.commands
    for a, b in zip(commands, commands[1:]):
        dt = b.timestamp - a.timestamp
        assert np.max(np.abs(a.target[:6] - b.target[:6])) <= .15 * max(dt, .02) + 5e-4


@pytest.mark.parametrize('failure', ['limit', 'workspace'])
def test_invalid_route_rejected_before_enable(config, failure):
    robot = MockRobot(config['robot'])
    target = robot.joints.copy()
    if failure == 'limit':
        target[4] = 2.
    else:
        # Even with valid endpoints, a sampled interior obstacle/workspace violation rejects the route.
        target[0] = .1
        original = robot.forward_position
        robot.forward_position = lambda q: np.array([9., 0., .3]) if .03 < q[0] < .07 else original(q)
    with pytest.raises(HardwareError):
        return_to_pose(robot, config, target)
    assert not robot.commands and not robot.armed


def test_stalled_robot_has_bounded_targets_and_times_out(config):
    class StalledRobot(MockRobot):
        def send_target(self, target):
            measured = self.joints.copy()
            command = super().send_target(target)
            self.joints = measured
            return command
    robot = StalledRobot(config['robot'])
    start = robot.joints.copy()
    target = start.copy()
    target[0] += .2
    with pytest.raises(HardwareError, match='Timed out'):
        return_to_pose(robot, config, target, timeout=1)
    assert not robot.armed and robot.holds == 1
    assert max(abs(c.target[0] - start[0]) for c in robot.commands) <= config['teleop']['max_target_lead_rad'] + 2e-5


def test_feedback_error_holds(config):
    robot = MockRobot(config['robot'], fault_after=7)
    target = robot.joints.copy()
    target[0] += .1
    with pytest.raises(HardwareError, match='Injected'):
        return_to_pose(robot, config, target)
    assert not robot.armed and robot.holds == 1


def test_motion_session_excludes_second_controller(config, tmp_path):
    # Use an isolated lock; an operator may be collecting on real can0 during tests.
    config['robot']['can_name'] = str(tmp_path)
    with motion_session(config):
        with pytest.raises(HardwareError, match='Another collection'):
            with motion_session(config):
                pytest.fail('Two controllers acquired the arm')
    with motion_session(config):
        pass


def recovery_authorization(config):
    return {'joint_index': 4, 'max_start_rad': float(np.deg2rad(71.138)),
            'limit_upper_rad': config['teleop']['joint_limits_rad'][4][1]}


def test_authorized_q5_recovery_first_then_remaining_joints(config):
    robot = MockRobot(config['robot'], control_gripper=False)
    robot.joints = np.deg2rad([-2.340, 54.007, -72.281, -1.582, 71.138, 4.011])
    start = robot.joints.copy()
    target = start.copy()
    target[4] = np.deg2rad(69.5)
    target[0] += .04
    result = return_to_pose(robot, config, target, timeout=5, recovery=recovery_authorization(config))
    assert result['q5_recovery'] and result['max_error_deg'] <= .5
    assert not robot.armed
    assert config['teleop']['joint_limits_rad'][4][1] == 1.22
    commands = np.array([c.target[:6] for c in robot.commands])
    outside = commands[:, 4] > 1.22
    np.testing.assert_allclose(commands[outside][:, [0, 1, 2, 3, 5]],
                               np.tile(start[[0, 1, 2, 3, 5]], (sum(outside), 1)), atol=2e-5)
    assert np.all(np.diff(commands[outside, 4]) <= 2e-5)


@pytest.mark.parametrize('case', ['no_authorization', 'greater_q5', 'other_joint'])
def test_recovery_is_narrow_and_rejects_before_enable(config, case):
    robot = MockRobot(config['robot'], control_gripper=False)
    robot.joints = np.deg2rad([-2.340, 54.007, -72.281, -1.582, 71.138, 4.011])
    target = robot.joints.copy()
    target[4] = np.deg2rad(69.5)
    auth = recovery_authorization(config)
    if case == 'no_authorization':
        auth = None
    elif case == 'greater_q5':
        robot.joints[4] = np.deg2rad(72.)
    else:
        robot.joints[1] = -.02
    with pytest.raises(HardwareError):
        return_to_pose(robot, config, target, recovery=auth)
    assert not robot.commands and not robot.armed


def test_ctrl_c_stops_return(config):
    class InterruptedRobot(MockRobot):
        def send_target(self, target):
            if len(self.commands) > 3:
                raise KeyboardInterrupt()
            return super().send_target(target)
    robot = InterruptedRobot(config['robot'])
    target = robot.joints.copy()
    target[0] += .2
    with pytest.raises(KeyboardInterrupt):
        return_to_pose(robot, config, target)
    assert not robot.armed and robot.holds == 1


def test_close_gripper_after_return_keeps_joints_and_reaches_zero(config):
    from piper_pi05.start_pose import close_gripper
    robot = MockRobot(config['robot'], control_gripper=False)
    initial = robot.joints.copy()
    result = close_gripper(robot, config)
    assert result['target_mm'] == 0 and abs(result['opening_mm']) <= 1
    assert robot.opening <= .001
    np.testing.assert_allclose(robot.joints, initial, atol=2e-5)
    assert robot.last_command.target[6] == 0
    assert not robot.armed and not robot.control_gripper
    commands = np.array([c.target[6] for c in robot.commands])
    assert np.all(np.diff(commands) <= 2e-5)


def test_blocked_gripper_stops_and_does_not_report_success(config):
    from piper_pi05.start_pose import close_gripper
    class BlockedGripper(MockRobot):
        def send_target(self, target):
            opening = self.opening
            result = super().send_target(target)
            self.opening = opening
            return result
    robot = BlockedGripper(config['robot'], control_gripper=False)
    with pytest.raises(HardwareError, match='closure timed out'):
        close_gripper(robot, config, timeout=.3)
    assert not robot.armed and not robot.control_gripper
    assert robot.last_command.target[6] == pytest.approx(1.)
    assert min(c.target[6] for c in robot.commands) >= .95 - 1e-5


def test_go_start_cli_returns_arm_then_closes_gripper(config, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from piper_pi05.start_pose import pose_command
    import piper_pi05.mock_hardware as hardware
    robot = MockRobot(config['robot'], control_gripper=False)
    path = tmp_path / 'start.json'
    save_pose(robot, config, path, mock=True)
    monkeypatch.setattr(hardware, 'MockRobot', lambda *args, **kwargs: robot)
    args = SimpleNamespace(command='go-start', mock=True, pose=str(path), timeout=5.)
    assert pose_command(args, config) == 0
    assert robot.opening <= .001
    assert not robot.connected and not robot.armed
