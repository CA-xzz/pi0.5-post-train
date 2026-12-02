"""Bounds for locally supervised policy execution."""
import numpy as np
from .control import vector7
from .types import HardwareError


def bounded_policy_target(desired, state, previous, dt, teleop, fk):
    desired = np.asarray(desired, dtype=float)
    state, previous = vector7(state), vector7(previous)
    if desired.shape != (7,) or not np.isfinite(desired).all():
        raise HardwareError("Policy returned invalid actions")
    if not 0 < dt <= teleop["watchdog_s"]:
        raise HardwareError("Policy control interval exceeded watchdog")
    limits = np.asarray(teleop["joint_limits_rad"])
    if np.any(state[:6] < limits[:,0]-1e-4) or np.any(state[:6] > limits[:,1]+1e-4):
        raise HardwareError("Measured joints outside limits")
    if np.any(desired[:6] < limits[:,0]-.05) or np.any(desired[:6] > limits[:,1]+.05):
        raise HardwareError("Predicted joints outside limits")
    if not -.1 <= desired[6] <= 1.1:
        raise HardwareError("Predicted gripper outside calibrated range")
    if np.max(np.abs(desired[:6]-state[:6])) > .35:
        raise HardwareError("Predicted action is too far from current joints")
    dt = min(dt, .05)
    step = teleop["joint_speed_rad_s"] * dt
    lead = teleop["max_target_lead_rad"]
    lower = np.maximum.reduce([limits[:,0], state[:6]-lead, previous[:6]-step])
    upper = np.minimum.reduce([limits[:,1], state[:6]+lead, previous[:6]+step])
    if np.any(lower > upper):
        raise HardwareError("Robot tracking exceeds the policy command bounds")
    joints = np.clip(desired[:6], lower, upper)
    opening = np.clip(desired[6], max(0., previous[6]-teleop["gripper_speed_s"]*dt),
                      min(1., previous[6]+teleop["gripper_speed_s"]*dt))
    position = np.asarray(fk(joints), dtype=float)
    box = np.asarray(teleop["workspace_m"])
    if position.shape != (3,) or not np.isfinite(position).all() or np.any(position < box[:,0]) or np.any(position > box[:,1]):
        raise HardwareError("Predicted target exceeds workspace")
    return vector7(np.r_[joints, opening])


def require_start_pose(state, initial_joints, tolerance=.15):
    state = vector7(state)
    if np.max(np.abs(state[:6] - np.asarray(initial_joints))) > tolerance:
        raise HardwareError("Return the arm to the recorded start pose before enabling")
