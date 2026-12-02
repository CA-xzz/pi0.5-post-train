"""SDL controller input; no robot/CAN access in this module or its test window."""
from pathlib import Path
import time
import numpy as np
import yaml
from .teleop import KeyboardState, MOTION_KEYS

DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / 'config/gamepad_agilex.yaml'
AXES = ('leftx', 'lefty', 'rightx', 'righty', 'triggerleft', 'triggerright')
BUTTONS = ('a', 'b', 'x', 'y', 'back', 'start', 'rightshoulder',
           'dpad_up', 'dpad_down', 'dpad_left', 'dpad_right')


def load_profile(path=None):
    c = yaml.safe_load(Path(path or DEFAULT_PROFILE).read_text())
    if c.get('layout') != 'agilex' or c.get('frame') not in ('base', 'tool'):
        raise ValueError('手柄布局须为 layout=agilex；frame 为 base（底座）或 tool（夹爪）')
    bounds = {'deadzone': (0.05, .4), 'trigger_deadzone': (.01, .4),
              'exponent': (1., 3.), 'rise_rate_s': (.5, 20.), 'precision_scale': (.05, 1.)}
    for key, (low, high) in bounds.items():
        if not np.isfinite(c[key]) or not low <= c[key] <= high:
            raise ValueError(f'手柄配置 {key} 必须在 {low} 到 {high} 之间')
    signs = np.asarray(c['axis_signs'], dtype=float)
    if signs.shape != (6,) or not np.all(np.isin(signs, [-1, 1])):
        raise ValueError('手柄 axis_signs 必须是六个 +1 或 -1')
    return c


def shape_axis(value, deadzone, exponent):
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.
    return float(np.sign(value) * ((min(magnitude, 1.) - deadzone) / (1. - deadzone)) ** exponent)


class GamepadState(KeyboardState):
    def __init__(self):
        super().__init__()
        self.motion = np.zeros(7)
        self.motion_frame = 'tool'
        self.input_ready = False
        self.input_neutral = False
        self.require_neutral = True
        self.input_status = '手柄尚未就绪'
        self.source_metadata = None

    def clear(self):
        super().clear()
        self.reset_motion()

    def reset_motion(self):
        self.motion[:] = 0
        self.require_neutral = True
        self.input_ready = False

    def event(self, kind, key=None):
        # A single motion source; keyboard stop/save/record actions remain available.
        if key in MOTION_KEYS:
            return None
        return super().event(kind, key)


class GamepadMapper:
    """Pure mapping and neutral gating, also used by the no-motion test window."""
    def __init__(self, profile):
        self.profile = profile
        self.previous_buttons = set()
        self.connected = False

    def update(self, state, axes, buttons=(), dt=.02, taps=()):
        buttons = set(buttons)
        pressed = (buttons | set(taps)) - self.previous_buttons
        self.previous_buttons = buttons
        if axes is None:
            was_connected = self.connected
            self.connected = False
            state.clear()
            state.input_neutral = False
            state.input_status = '手柄已断开；重新连接后请重启窗口'
            return ['halt'] if was_connected else []
        a = np.asarray(axes, dtype=float)
        if a.shape != (6,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1.001) or np.any(a[4:] < 0):
            state.clear()
            state.input_status = '手柄输入异常，运动已停止'
            return ['halt']
        if not self.connected:
            state.clear()
        self.connected = True
        c = self.profile
        state.motion_frame = c['frame']
        dpad = (int('dpad_right' in buttons) - int('dpad_left' in buttons),
                int('dpad_up' in buttons) - int('dpad_down' in buttons))
        state.input_neutral = bool(np.all(np.abs(a[:4]) <= c['deadzone']) and
                                   np.all(a[4:] <= c['trigger_deadzone']) and
                                   not any(b.startswith('dpad_') for b in buttons))
        if 'b' in pressed:
            state.clear()
            state.input_status = '已停止；松开摇杆后按 Y 使能或 A 录制'
            return ['halt']
        if not state.focused:
            state.clear()
            state.input_status = '窗口未聚焦，手柄控制已停止'
            return []
        if state.require_neutral:
            state.motion[:] = 0
            if not state.input_neutral or buttons & {'a', 'b', 'x', 'y', 'back', 'start'}:
                state.input_status = '请松开摇杆、扳机和操作按键'
                return []
            state.require_neutral = False
            state.input_ready = True
            pressed = set()  # Startup/reconnect cannot activate from a held button.
        state.input_ready = True
        stick = np.array([shape_axis(v, c['deadzone'], c['exponent']) for v in a[:4]])
        trigger = np.array([shape_axis(v, c['trigger_deadzone'], 1.) for v in a[4:]])
        from ._vendor.gamepad_piper import pose_input
        desired = pose_input(stick, dpad, trigger)
        desired[:6] *= np.asarray(c['axis_signs'])
        for part in (desired[:3], desired[3:6]):
            part /= max(1., np.linalg.norm(part))
        if 'rightshoulder' in buttons:
            desired *= c['precision_scale']
        # Smooth increasing speed. Release/deceleration is immediate; reverse passes zero.
        limit = c['rise_rate_s'] * np.clip(dt, 0., .05)
        for i, goal in enumerate(desired):
            previous = state.motion[i]
            if previous * goal < 0:
                state.motion[i] = 0.
            elif abs(goal) <= abs(previous):
                state.motion[i] = goal
            else:
                state.motion[i] = previous + np.clip(goal - previous, -limit, limit)
        frame_label = '固定底座坐标系' if c['frame'] == 'base' else '夹爪坐标系'
        mode = '松灵适配布局｜十字键旋转 X/Y｜' + frame_label
        state.input_status = '已连接｜' + mode + ('｜精细速度' if 'rightshoulder' in buttons else '')
        # Discard needs a deliberate two-button combination, never a lone face button.
        if 'back' in buttons and 'y' in pressed:
            return ['discard']
        actions = [action for button, action in (('a', 'toggle_record'), ('x', 'save'), ('y', 'enable'),
                                               ('start', 'flush_batch'))
                   if button in pressed]
        if len(actions) > 1:
            state.clear()
            return ['halt']
        return actions


class SDLGamepad:
    def __init__(self, index=0, profile=None):
        import pygame as pg
        from pygame._sdl2 import controller
        self.pg, self.api = pg, controller
        pg.joystick.init()
        controller.init()
        controller.set_eventstate(True)
        if index < 0 or index >= controller.get_count():
            raise ValueError('未找到所选手柄；请通过 USB／接收器连接，并切换至 360 模式')
        if not controller.is_controller(index):
            raise ValueError('SDL 尚未识别此手柄映射；请切换至 360 模式，先运行 gamepad-test')
        self.device = controller.Controller(index)
        self.mapper = GamepadMapper(profile or load_profile())
        self.axis_ids = [getattr(pg, 'CONTROLLER_AXIS_' + name.upper()) for name in AXES]
        self.button_ids = {getattr(pg, 'CONTROLLER_BUTTON_' + name.upper()): name for name in BUTTONS}
        mapping = self.device.get_mapping()
        required = {'leftx', 'lefty', 'rightx', 'righty', 'lefttrigger', 'righttrigger',
                    'a', 'b', 'x', 'y', 'back', 'rightshoulder',
                    'dpup', 'dpdown', 'dpleft', 'dpright'}
        if not required <= mapping.keys():
            self.device.quit()
            raise ValueError('手柄映射缺少摇杆、扳机或必要按键；请先切换至 360 模式')
        # Open by device index explicitly: pygame 2.6.1 as_joystick() is unsafe
        # after device instance IDs diverge from indices (hotplug/reinitialization).
        self.joystick = pg.joystick.Joystick(index)
        self.instance_id = self.joystick.get_instance_id()
        self.metadata = {'type': 'sdl_gamepad', 'name': self.device.name,
                         'guid': self.joystick.get_guid(), 'mapping': mapping,
                         'profile': self.mapper.profile}
        import json
        self.metadata['upstream'] = json.loads((Path(__file__).parent / '_vendor/gamepad_piper/UPSTREAM.json').read_text())
        self.last_poll = time.monotonic()

    def poll(self, state, events):
        now = time.monotonic()
        dt, self.last_poll = now - self.last_poll, now
        taps = set()
        for event in events:
            if event.type == self.pg.CONTROLLERBUTTONDOWN and event.instance_id == self.instance_id:
                if event.button in self.button_ids:
                    taps.add(self.button_ids[event.button])
        try:
            attached = self.device.attached()
            axes = ([self.device.get_axis(i) / (32768. if n >= 4 else 32767.)
                     for n, i in enumerate(self.axis_ids)] if attached else None)
            if axes is not None:
                axes = np.clip(axes, [-1, -1, -1, -1, 0, 0], 1)
            buttons = {name for i, name in self.button_ids.items() if self.device.get_button(i)} if attached else set()
        except self.pg.error:
            axes, buttons = None, set()
        return self.mapper.update(state, axes, buttons, dt, taps)

    def close(self):
        self.device.quit()
        self.joystick.quit()
        self.api.quit()


def test_window(index=0, profile_path=None):
    from .visualization import LocalWindow
    window = LocalWindow('手柄测试 · 不连接机械臂或相机')
    window.input_test = True
    try:
        window.use_gamepad(index, load_profile(profile_path))
        state = GamepadState()
        clock = window.pg.time.Clock()
        last_action = '暂无按键操作'
        window.banner = {'title': '仅测试输入，不会运动', 'color': (111, 179, 255),
                         'record': '不录制', 'save': '不写入数据集', 'frames': 0}
        labels = {'enable': '使能', 'halt': '停止', 'toggle_record': '开始／结束并回位',
                  'save': '确认成功片段', 'discard': '丢弃', 'stop': '仅停止录制', 'flush_batch': '批量写入并校验'}
        while True:
            actions = window.poll(state)
            if 'quit' in actions:
                break
            if actions:
                last_action = '收到操作：' + '、'.join(labels.get(a, a) for a in actions)
            window.draw(lines=[f'手柄：{window.gamepad.metadata["name"]}', state.input_status,
                               '输出比例：' + '　'.join(f'{n} {v:+.2f}' for n, v in zip(('X', 'Y', 'Z', 'Rx', 'Ry', 'Rz'), state.motion)),
                               f'夹爪：{state.motion[6]:+.2f}（正为张开，负为闭合）', last_action,
                               '推摇杆查看比例，松手应回零；按 Esc 关闭。此窗口不发送机械臂指令。'])
            clock.tick(30)
    finally:
        window.close()
    return 0
