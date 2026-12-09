"""Local key state and an independent control-loop watchdog."""
from contextlib import contextmanager
import signal
import threading
import time
from .control import KEY_PAIRS, EEF_KEY_PAIRS
from .types import HardwareError

MOTION_KEYS = {key for pair in KEY_PAIRS + EEF_KEY_PAIRS for key in pair} | {'z', 'x'}
ACTIONS = {'e': 'enable', 'space': 'halt', 'n': 'toggle_record', 'p': 'stop',
           'return': 'save', 'backspace': 'discard', 'escape': 'quit', 'f8': 'flush_batch',
           'tab': 'intervention', 'f9': 'save_failure'}


class KeyboardState:
    def __init__(self):
        self.held = set()
        self.focused = True

    def clear(self):
        self.held.clear()

    def event(self, kind, key=None):
        if kind == 'focus_lost':
            self.focused = False
            self.clear()
            return 'halt'
        if kind == 'focus_gained':
            self.focused = True
            self.clear()
            return None
        if kind == 'quit':
            self.clear()
            return 'quit'
        if kind == 'up':
            self.held.discard(key)
            return None
        if kind == 'down' and self.focused:
            if key in self.held:
                return None  # Ignore repeat KEYDOWN for episode and enable actions.
            self.held.add(key)
            action = ACTIONS.get(key)
            if action in ('halt', 'quit'):
                self.clear()
            return action
        return None


class Watchdog:
    def __init__(self, robot, timeout):
        self.robot, self.timeout = robot, timeout
        self.last_beat = time.monotonic()
        self.error = None
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name='piper-watchdog', daemon=True)
        self.thread.start()

    def beat(self):
        self.last_beat = time.monotonic()
        self.check()

    def check(self):
        if self.error:
            raise HardwareError(self.error)

    def _run(self):
        while not self.stop_event.wait(.01):
            with self.robot.control_lock:
                if self.robot.armed and time.monotonic() - self.last_beat > self.timeout:
                    self.error = 'Control watchdog expired; motion stopped'
                    try:
                        self.robot.hold()
                    except Exception as error:
                        self.error += f': {error}'

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1)


@contextmanager
def exit_signals():
    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous = {s: signal.signal(s, terminate) for s in (signal.SIGHUP, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
