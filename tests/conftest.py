import copy
import numpy as np
import pytest
from piper_pi05.config import load_config
from piper_pi05.types import CameraFrame, Observation, RobotSample


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg['dataset_root'] = str(tmp_path / 'dataset')
    cfg['source'] = 'mock'
    cfg['teleop']['mode'] = 'joint'
    return cfg


def observation(index, *, offset=0):
    stamp = 100.0 + offset + index * .1
    joints = np.array([.001 * index, .3, -.3, 0, 0, 0])
    state = np.r_[joints, .8].astype(np.float32)
    action = np.r_[joints + np.array([.005, 0, 0, 0, 0, 0]), .75].astype(np.float32)
    robot = RobotSample(stamp, np.array([.25, 0, .2, 0, 0, 0]), joints, .080, .8,
                        {'ctrl_mode': 1, 'arm_status': 0, 'err_code': 0}, {'source': 'mock'})
    cameras = {}
    for n, name in enumerate(('image', 'image2')):
        rgb = np.full((256, 256, 3), [index * 15 % 256, 70 + 50 * n, 20], dtype=np.uint8)
        cameras[name] = CameraFrame(rgb, stamp - n * .005, index, stamp, 'mock_monotonic', stamp)
    return Observation(stamp, robot, cameras, action, stamp + .002, stamp + .003, state)


def fill_episode(writer, task='Pick the block', count=5, offset=0):
    episode = writer.new_episode(task)
    for i in range(count):
        episode.append(observation(i, offset=offset))
    episode.stop()
    return episode
