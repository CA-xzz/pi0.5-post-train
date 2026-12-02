from pathlib import Path
import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/keyboard.yaml'


def load_config(path=None):
    config = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    validate_config(config)
    return config


def validate_config(c):
    if c['action'] != {'representation': 'joint_absolute', 'use_relative_actions': False}:
        raise ValueError('Only joint_absolute with use_relative_actions=false is supported; use config/keyboard.yaml')
    if set(c['cameras']) != {'image', 'image2'}:
        raise ValueError('Configure exactly image and image2')
    if not 1 <= c['fps'] <= c['control_hz'] <= 100 or c['control_hz'] % c['fps']:
        raise ValueError('control_hz must be an integer multiple of dataset fps, within [1,100]')
    t, r = c['teleop'], c['robot']
    if t['mode'] not in ('joint', 'eef'):
        raise ValueError('teleop.mode must be joint or eef')
    if t['mode'] == 'eef':
        ik = t['ik']
        if ik['backend'] != 'trac_ik' or ik['tcp_frame'] not in ('link6', 'piper_grasp_tcp'):
            raise ValueError('Use trac_ik with link6 or piper_grasp_tcp')
        if r['dh_is_offset'] != 1:
            raise ValueError('The reused IK model requires dh_is_offset=1')
        if not 0 < t['translation_speed_m_s'] <= .05 or not 0 < t['rotation_speed_rad_s'] <= .3:
            raise ValueError('EEF speed must be <= 0.05 m/s and <= 0.3 rad/s')
        if not .001 <= ik['timeout_s'] <= .005 or not ik['timeout_s'] <= ik['budget_s'] <= .03:
            raise ValueError('IK timeout must be 1..5 ms; total budget must be <= 30 ms')
        if not 0 < ik['position_tolerance_m'] <= .0001 or not 0 < ik['rotation_tolerance_rad'] <= .001:
            raise ValueError('IK pose error tolerances are too large')
    limits = np.asarray(t['joint_limits_rad'], dtype=float)
    if limits.shape != (6, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('joint_limits_rad must contain six finite [lower, upper] pairs')
    if not 0 < t['joint_speed_rad_s'] <= .5 or not 0 < t['gripper_speed_s'] <= 2:
        raise ValueError('Joint speed must be in (0,0.5] rad/s; gripper speed in (0,2]/s')
    if not 0 < t['max_target_lead_rad'] <= .15:
        raise ValueError('max_target_lead_rad must be in (0,0.15]')
    if not 1 <= r['speed_percent'] <= 20 or not 0 < r['gripper_effort_nm'] <= 5:
        raise ValueError('SDK speed must be 1..20%; gripper effort must be (0,5] Nm')
    if not 0 <= r['gripper_closed_m'] < r['gripper_open_m'] <= .10:
        raise ValueError('Gripper endpoints must satisfy 0 <= closed < open <= 0.10 m')
    if not 2 / c['control_hz'] <= t['watchdog_s'] <= .5:
        raise ValueError('watchdog_s must allow two control ticks and be <= 0.5s')
    box = np.asarray(t['workspace_m'], dtype=float)
    if box.shape != (3, 2) or not np.isfinite(box).all() or np.any(box[:, 0] >= box[:, 1]):
        raise ValueError('workspace_m must contain three finite XYZ bounds')
    if len(c['camera_output_size']) != 2 or min(c['camera_output_size']) <= 0:
        raise ValueError('Invalid camera output size')
    for key in ('max_age_s', 'max_skew_s', 'max_pair_skew_s', 'max_sample_gap_s', 'max_command_delay_s'):
        if not np.isfinite(c['sync'][key]) or c['sync'][key] <= 0:
            raise ValueError(f'Invalid sync.{key}')
