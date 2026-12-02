import numpy as np
import pytest
from piper_pi05.config import load_config
from piper_pi05.policy_control import bounded_policy_target, require_start_pose
from piper_pi05.types import HardwareError


@pytest.fixture
def setup():
    t = load_config()["teleop"]
    state = np.array([0.,1.,-1.,0.,.5,0.,.5],dtype=np.float32)
    return t,state


def test_joint_speed_tracking_and_gripper_bounds(setup):
    t,s = setup
    a = s + np.array([.1,.1,.1,.1,.1,.1,.5])
    result = bounded_policy_target(a,s,s,.02,t,lambda q: np.array([.2,0.,.2]))
    assert np.max(np.abs(result[:6]-s[:6])) <= t["joint_speed_rad_s"]*.02+1e-6
    assert abs(result[6]-s[6]) <= t["gripper_speed_s"]*.02+1e-6


@pytest.mark.parametrize("case",["nan","jump","workspace","timeout","limits"])
def test_invalid_commands_blocked(setup,case):
    t,s = setup
    a=s.copy(); dt=.02; position=np.array([.2,0.,.2])
    if case=="nan": a[0]=float("nan")
    if case=="jump": a[0]=.8
    if case=="workspace": position[2]=2.
    if case=="timeout": dt=1.
    if case=="limits": a[2]=.1
    with pytest.raises(HardwareError):
        bounded_policy_target(a,s,s,dt,t,lambda q:position)


def test_start_pose_required(setup):
    _,s=setup
    require_start_pose(s,s[:6])
    with pytest.raises(HardwareError):
        require_start_pose(s,s[:6]+.3)
