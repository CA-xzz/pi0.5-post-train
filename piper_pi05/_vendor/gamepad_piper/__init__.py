"""Input/pose math adapted from kehuanjack/Gamepad_PiPER (MIT).

Copyright (c) 2025 科幻木影. See LICENSE and UPSTREAM.json in this directory.
Source: src/gamepad_base.py, GamepadBase._update_pose_mode and _update_gripper.
Changes: pure functions, normalized velocities, radians, no SDK/GUI/IK side effects;
only continuous gripper direction is retained (no endpoint jump behavior).
"""
import numpy as np
from scipy.spatial.transform import Rotation


def pose_input(sticks, dpad, triggers):
    """Return tool-local [X,Y,Z,Rx,Ry,Rz,gripper] input in the upstream layout.

    sticks: SDL left_x,left_y,right_x,right_y after deadzone/curve.
    dpad: (right - left, up - down), matching pygame's original hat convention.
    triggers: left,right in 0..1. Positive gripper means opening.
    """
    left_x, left_y, right_x, right_y = sticks
    # Directly adapted from upstream d_local and r_local expressions.
    d_local = np.array([left_y, -left_x, -right_y])
    r_local = np.array([dpad[0], -dpad[1], right_x])
    return np.r_[d_local, r_local, triggers[1] - triggers[0]]


def integrate_tool_pose(current, translation_step, rotation_step):
    """Compose the upstream tool-frame increment; angles are radians here."""
    current = np.asarray(current, dtype=float)
    current_orientation = Rotation.from_matrix(current[:3, :3])
    rotation_local = Rotation.from_euler('xyz', rotation_step)
    new_orientation = current_orientation * rotation_local
    displacement_world = current_orientation.apply(translation_step)
    desired = current.copy()
    desired[:3, 3] = current[:3, 3] + displacement_world
    desired[:3, :3] = new_orientation.as_matrix()
    return desired
