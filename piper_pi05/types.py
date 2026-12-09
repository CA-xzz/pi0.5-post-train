from dataclasses import dataclass, field
import numpy as np


class HardwareError(RuntimeError):
    pass


@dataclass
class CameraFrame:
    rgb: np.ndarray
    timestamp: float
    sequence: int
    raw_timestamp: float | None = None
    timestamp_domain: str = "host_monotonic_receive"
    receive_timestamp: float | None = None
    repeated_content: int = 0
    read_duration_s: float = 0.0
    capture_interval_s: float | None = None
    estimated_dropped_frames: int = 0


@dataclass
class RobotSample:
    timestamp: float
    pose: np.ndarray
    joints: np.ndarray
    opening_m: float
    effort_nm: float
    status: dict
    raw: dict = field(default_factory=dict)


@dataclass
class Observation:
    timestamp: float
    robot: RobotSample
    cameras: dict[str, CameraFrame]
    action: np.ndarray
    command_timestamp: float
    command_completed_timestamp: float
    state: np.ndarray
    is_human_intervention: bool = False



@dataclass
class Command:
    target: np.ndarray
    timestamp: float
    completed_timestamp: float
