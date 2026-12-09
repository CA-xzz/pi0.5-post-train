"""Chinese local collection status, camera preview and offline replay."""
import os
from pathlib import Path
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
from .teleop import KeyboardState
from .control import state_vector
from .ui_text import chinese, task_text


def collection_status(recorder, saving=False, message=''):
    result = getattr(recorder, 'last_result', None) or {}
    writer = getattr(recorder, 'writer', None)
    queued = getattr(writer, 'queued_count', 0)
    batch_size = getattr(recorder, 'batch_size', 1)
    episode = recorder.episode
    if message.startswith('CONTROL ERROR'):
        title, color = '异常停止', (245, 112, 112)
    elif recorder.returning:
        title, color = '自动回位中', (187, 157, 255)
    elif saving:
        title, color = '保存中，请稍候', (111, 179, 255)
    elif result.get('state') == 'batch_error':
        title, color = '批量写入未完成', (245, 112, 112)
    elif recorder.recording:
        title, color = '正在录制', (255, 112, 112)
    elif episode is not None:
        title, color = '录制结束，待保存', (255, 199, 99)
    elif result.get('state') in ('saved', 'batch_saved'):
        title, color = '保存成功', (100, 220, 164)
    elif result.get('state') == 'queued':
        title, color = '已暂存，可采下一条', (100, 220, 164)
    elif result.get('state') == 'discarded':
        title, color = '片段已丢弃', (180, 190, 205)
    else:
        title, color = '准备就绪', (111, 179, 255)
    frames = episode.count if episode is not None else result.get('frames', 0)
    if saving:
        save = '正在写入并校验'
    elif episode is not None:
        save = '尚未保存'
    elif queued:
        save = f'待批量写入 {queued}/{batch_size} 条'
    elif result.get('state') == 'batch_saved':
        save = f"本批 {result['episodes']} 条校验通过"
    elif result.get('state') == 'saved':
        save = f"第 {result['index'] + 1} 条已保存"
    elif result.get('state') == 'discarded':
        save = '已丢弃，不用于训练'
    else:
        save = '尚无新片段'
    return {'title': title, 'color': color, 'record': '正在录制' if recorder.recording else '未在录制',
            'save': save, 'frames': frames}


class LocalWindow:
    def __init__(self, title='Piper 机械臂 · 本地数据采集'):
        import pygame
        self.pg = pygame
        self.control_mode = 'eef'
        self.gamepad = None
        self.input_test = False
        pygame.display.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((1180, 900))
        pygame.display.set_caption(title)
        font_path = next((str(p) for p in (
            Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
            Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')) if p.exists()), None)
        font_path = font_path or pygame.font.match_font('notosanscjksc,droidsansfallback,wqyzenhei')
        if font_path is None:
            raise RuntimeError('未找到中文字体，请安装 Noto Sans CJK 字体。')
        self.font = pygame.font.Font(font_path, 18)
        self.small_font = pygame.font.Font(font_path, 16)
        self.title_font = pygame.font.Font(font_path, 27)
        self.banner = {'title': '正在连接设备', 'color': (111, 179, 255),
                       'record': '未在录制', 'save': '尚无新片段', 'frames': 0}
        self.summary = '正在准备窗口'
        pygame.key.set_repeat()

    def use_gamepad(self, index=0, profile=None):
        from .gamepad import SDLGamepad
        self.gamepad = SDLGamepad(index, profile)

    def poll(self, keys):
        p = self.pg
        actions = []
        events = p.event.get()
        for event in events:
            action = None
            if event.type == p.QUIT:
                action = keys.event('quit')
            elif event.type in (p.KEYDOWN, p.KEYUP):
                action = keys.event('down' if event.type == p.KEYDOWN else 'up', p.key.name(event.key))
            elif event.type == p.WINDOWFOCUSLOST:
                action = keys.event('focus_lost')
            elif event.type == p.WINDOWFOCUSGAINED:
                keys.event('focus_gained')
            if action:
                actions.append(action)
        if self.gamepad:
            actions.extend(self.gamepad.poll(keys, events))
            self.gamepad_status = keys.input_status
        return actions

    def _text(self, text, x, y, color=(225, 232, 241), font=None):
        self.screen.blit((font or self.font).render(text, True, color), (x, y))

    def _wrap(self, text, width):
        line, used = '', 0
        for char, metric in zip(text, self.font.metrics(text)):
            advance = metric[4] if metric else self.font.size(char)[0]
            if line and (used + advance > width or char == '\n'):
                yield line
                line, used = '', 0
            if char != '\n':
                line += char
                used += advance
        if line:
            yield line

    def draw(self, frames=None, *, lines=()):
        p = self.pg
        self.screen.fill((17, 24, 36))
        self._text('机械臂数据采集', 22, 15, font=self.title_font)
        self._text('录制 → 回位 → 确认 → 下一条', 818, 24, (151, 169, 192))
        if any(str(line).startswith('CONTROL ERROR') for line in lines):
            self.banner = {**self.banner, 'title': '异常停止', 'record': '未在录制',
                           'color': (245, 112, 112)}
        cards = [('当前状态', self.banner['title'], self.banner['color']),
                 ('录制状态', self.banner['record'], (255, 112, 112) if self.banner['record'] == '正在录制' else (192, 204, 222)),
                 ('保存状态', self.banner['save'], (100, 220, 164) if '已保存' in self.banner['save'] else (255, 199, 99))]
        for i, (label, value, color) in enumerate(cards):
            x = 20 + 388 * i
            p.draw.rect(self.screen, (29, 40, 57), (x, 67, 368, 90), border_radius=12)
            self._text(label, x + 16, 75, (151, 169, 192), self.small_font)
            self._text(value, x + 16, 101, color, self.title_font)
        for i, (name, label) in enumerate((('image', '外部相机'), ('image2', '腕部相机'))):
            x = 20 + i * 582
            if self.input_test:
                label = ('摇杆输入测试', '操作按键测试')[i]
            self._text(label, x + 8, 169)
            p.draw.rect(self.screen, (9, 15, 23), (x, 200, 558, 340), border_radius=8)
            if frames and name in frames:
                frame = frames[name]
                rgb = frame.rgb if hasattr(frame, 'rgb') else frame
                surface = p.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
                scale = min(558 / surface.get_width(), 340 / surface.get_height())
                size = (round(surface.get_width() * scale), round(surface.get_height() * scale))
                self.screen.blit(p.transform.scale(surface, size), (x + (558-size[0])//2, 200+(340-size[1])//2))
            else:
                hint = ('推动摇杆，观察下方输出比例' if i == 0 else '按键只显示操作，不连接机械臂') if self.input_test else '等待相机画面……'
                self._text(hint, x + (558-self.font.size(hint)[0])//2, 350, (151, 169, 192))
        controls = ('平移正／负向：W/S 沿 X　A/D 沿 Y　Y/H 沿 Z　旋转：U/O 绕 X　K/I 绕 Y　J/L 绕 Z'
                    if self.control_mode == 'eef' else
                    '关节正／负向：W/S 第1轴　A/D 第2轴　R/F 第3轴　I/K 第4轴　J/L 第5轴　U/O 第6轴')
        if self.gamepad:
            controls = '松灵布局：左摇杆 X/Y　右摇杆 Z/绕Z　十字键 绕X/Y　LT 闭合／RT 张开　RB 精细速度'
            self._text(controls, 24, 550, (183, 201, 225), self.small_font)
            self._text('A 开始／结束并回位　X 确认成功　B 停止　Y 使能　Select＋Y 丢弃回位　Start 提交', 24, 578)
            hint = ('当前为固定底座坐标系：移动方向不随夹爪转向变化。'
                    if self.gamepad.mapper.profile['frame'] == 'base' else
                    '当前为夹爪坐标系：运动方向随夹爪朝向变化。')
            self._text(hint + 'F8 批量写入，Esc 退出；无需按住使能键。', 24, 607, (151, 169, 192), self.small_font)
        else:
            self._text(controls, 24, 550, (183, 201, 225), self.small_font)
            self._text('N 开始／结束并回位　回车 确认成功　退格 丢弃回位　F8 提交　空格 停止　Esc 退出', 24, 578)
            self._text('E 手动控制　Z 闭合夹爪／X 张开夹爪　｜　窗口失焦会停止；待保存时按 N 可再次回位。', 24, 607, (151, 169, 192), self.small_font)
        p.draw.rect(self.screen, (24, 34, 49), (20, 642, 1140, 238), border_radius=10)
        y = 651
        for raw in lines:
            for line in self._wrap(chinese(raw), 1104):
                if y + self.font.get_height() > 876:
                    break
                self._text(line, 36, y)
                y += 28
        p.display.flip()

    def show_state(self, frames, robot, recorder, message, task, saving=False):
        state = state_vector(robot, recorder.config['robot'])
        self.banner = collection_status(recorder, saving, message)
        count = self.banner['frames']
        approved = getattr(recorder.writer, 'validated_count', len(getattr(recorder.writer, 'manifest', {}).get('approved_episodes', [])))
        queued = getattr(recorder.writer, 'queued_count', 0)
        batch_size = getattr(recorder, 'batch_size', 1)
        details = [f'任务：{task_text(task)}', chinese(message),
                   f'计时：{recorder.recording_elapsed_s:.1f} 秒　帧数：{count}　待写入：{queued}/{batch_size} 条　已校验：{approved} 条　控制：{"已接管" if recorder.robot.armed else "已停止"}',
                   '关节角度（度）：' + '　'.join(f'{q:+.1f}' for q in np.rad2deg(state[:6])) + f'　夹爪开度：{robot.opening_m * 1000:.1f} 毫米']
        if getattr(recorder, 'rollout', None):
            role = '人工接管' if recorder.intervening else '策略执行'
            details.append(f'{role} · Tab 切换控制' if recorder.recording
                           else '结束后：回车保存成功，F9 保存失败，退格丢弃')
        if saving and getattr(recorder.writer, 'batch_status', ''):
            details[1] = recorder.writer.batch_status
        if hasattr(recorder.jog, 'kinematics'):
            pose = recorder.jog.kinematics.forward(state[:6])
            details.append('末端位置（毫米）：' + '　'.join(f'{axis} {v:+.1f}' for axis, v in zip('XYZ', pose[:3, 3] * 1000)) + '　' + chinese(recorder.jog.status))
        details.append('相机预览：外部相机正常　｜　腕部相机正常')
        if self.gamepad:
            details.append('手柄：' + getattr(self, 'gamepad_status', '等待输入'))
        # Keep raw errors available to scripted UI tests and the error banner.
        if message.startswith('CONTROL ERROR'):
            details[1] = message
        self.draw(frames, lines=details)

    def close(self):
        if self.gamepad:
            self.gamepad.close()
        self.pg.quit()


def visualize(root, episode_index=0):
    import time
    from .validator import load_dataset
    dataset, metadata = load_dataset(root)
    if not 0 <= episode_index < dataset.num_episodes:
        raise ValueError('Episode index out of range')
    indices = [i for i in range(len(dataset.hf_dataset)) if dataset.hf_dataset[i]['episode_index'].item() == episode_index]
    window, keys = LocalWindow('Piper 离线回放 · 不连接机械臂'), KeyboardState()
    window.banner = {'title': '离线回放', 'color': (111, 179, 255), 'record': '未在录制', 'save': '只读查看', 'frames': 0}
    cursor, playing, deadline = 0, True, time.monotonic()
    try:
        while True:
            actions = window.poll(keys)
            if 'quit' in actions:
                break
            if 'halt' in actions and keys.focused:
                playing = not playing
            if 'right' in keys.held:
                cursor = min(cursor + 1, len(indices) - 1)
                playing = False
            if 'left' in keys.held:
                cursor = max(0, cursor - 1)
                playing = False
            item = dataset[indices[cursor]]
            frames = {n: (item[f'observation.images.{n}'].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                      for n in ('image', 'image2')}
            window.draw(frames, lines=[f'第 {episode_index+1} 条片段　当前帧 {cursor+1}/{len(indices)}　空格播放／暂停，方向键逐帧查看',
                                      '实测状态：' + np.array2string(item['observation.state'].numpy(), precision=3),
                                      '控制目标：' + np.array2string(item['action'].numpy(), precision=3), '任务：' + task_text(item['task'])])
            if playing and time.monotonic() >= deadline:
                cursor = (cursor + 1) % len(indices)
                deadline = time.monotonic() + 1 / metadata['config']['fps']
            time.sleep(.01)
    finally:
        window.close()
