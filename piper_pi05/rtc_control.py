"""RTC action timeline owned solely by the control thread (no hardware access)."""
from dataclasses import dataclass
import math

import numpy as np

from .types import HardwareError

DEFAULT_REFINER_STEPS = 49
DEFAULT_BLEND_STEPS = 20


def validate_rtc_settings(refiner_steps=DEFAULT_REFINER_STEPS, blend_steps=DEFAULT_BLEND_STEPS):
    if type(refiner_steps) is not int or not 1 <= refiner_steps < 50:
        raise ValueError("RTC refiner must be an integer from 1 to 49 remaining steps")
    if type(blend_steps) is not int or not 1 <= blend_steps <= 50:
        raise ValueError("RTC blend must be an integer from 1 to 50 prefix steps")


@dataclass(frozen=True)
class RTCRequest:
    generation: int
    origin: float | None
    prefix: np.ndarray | None


class RTCActionTimeline:
    def __init__(self, fps=25, max_age=1., refiner_steps=DEFAULT_REFINER_STEPS):
        validate_rtc_settings(refiner_steps=refiner_steps)
        self.fps, self.max_age = fps, max_age
        self.refiner_steps = refiner_steps
        self.generation = 0
        self.clear()

    def clear(self):
        self.generation += 1
        self.actions = self.normalized = self.origin = self.updated = None

    def _index(self, now):
        return max(0, math.floor((now - self.origin) * self.fps + 1e-8))

    def _check(self, now):
        if now - self.updated > self.max_age or self._index(now) >= len(self.actions):
            raise HardwareError("RTC action queue expired; motion stopped")

    def request(self, now):
        if self.actions is None:
            return RTCRequest(self.generation, None, None)
        self._check(now)
        index = self._index(now)
        return RTCRequest(self.generation, self.origin + index / self.fps,
                          self.normalized[index:].copy())

    def ready_to_request(self, now):
        """Refiner is the remaining-action threshold, counted on the live timeline."""
        if self.actions is None:
            return True
        self._check(now)
        return len(self.actions) - self._index(now) <= self.refiner_steps

    def merge(self, actions, normalized, request, now, *, max_delay=None):
        if request.generation != self.generation:
            return None  # A stop/re-enable invalidated this in-flight prediction.
        actions, normalized = np.asarray(actions), np.asarray(normalized)
        if (actions.shape != (50, 7) or normalized.shape != (50, 7)
                or not np.isfinite(actions).all() or not np.isfinite(normalized).all()):
            raise HardwareError("Invalid RTC action chunk")
        origin = now if request.origin is None else request.origin
        skipped = max(0, math.floor((now - origin) * self.fps + 1e-8))
        if skipped >= self.max_age * self.fps:
            raise HardwareError("RTC result arrived beyond its execution horizon")
        if max_delay is not None and skipped > max_delay:
            raise HardwareError("RTC result arrived beyond the trained delay range")
        self.actions, self.normalized = actions.copy(), normalized.copy()
        self.origin, self.updated = origin, now
        return skipped

    def target(self, now):
        if self.actions is None:
            return None
        self._check(now)
        return self.actions[self._index(now)].copy()
