"""Chinese presentation text; raw exceptions and dataset task labels stay intact."""
import ast
import re

MESSAGES = {
 'Checking robot and cameras. Startup does not enable motion.': '正在连接机械臂和两路相机，请稍候……',
 'Release movement keys. N enables and records; E enables manual jogging.': '点击窗口并松开运动键，按 N 开始录制；按 E 可先手动调整姿态。',
 'Stopped. Focus window + N returns to start; Enter saves; Backspace discards.': '已停止。点击窗口后按 N 回位；按回车保存，按退格丢弃。',
 'Returning to start and closing gripper. Space/Esc stops.': '正在回到起始姿态并闭合夹爪；按空格或 Esc 可中止。',
 'Return cancelled; episode retained': '已取消回位，录制片段已保留；可按 N 重试回位。',
 'Returned; gripper closed. Enter saves, Backspace discards; then N starts next episode.': '回位完成，夹爪已闭合。请按回车／X 确认成功或退格丢弃，再开始下一条。',
 'Saving episode; wait for validation to finish': '正在保存并校验数据，请等待完成。',
 'Enabled. Movement keys jog; N starts recording. Space stops.': '已开启手动控制，尚未录制。按 N 开始录制，按空格停止。',
 'Recording. N ends and returns to start; P/Space stops only.': '正在录制。再按 N 结束并回位；P 或空格仅停止，不自动回位。',
 'Episode ended. Enter saves success; Backspace discards.': '录制已结束，尚未保存。按回车保存，按退格丢弃。',
 'Press N or P before Enter': '请先按 N 或 P 结束录制，再按回车保存。',
 'A pending episode with at least two frames is required': '需要至少 2 帧的已结束片段才能保存。',
 'Saving with official LeRobot API and validating...': '正在写入数据并校验，请稍候；此时尚未完成保存。',
 'Episode discarded. Press N to begin again.': '当前片段已丢弃，不会用于训练。按 N 开始新的一条。',
 'CONTROL ERROR | motion and recording stopped': '控制异常：运动和录制均已停止',
 'Images are the last available frames; feedback may be stale.': '画面为上次可用的图像，当前设备反馈可能已中断。',
 'Episode retained. Enter saves success; Backspace discards; Esc exits.': '片段已保留。回车保存、退格丢弃、Esc 退出。',
 'Correct the reported fault before pressing E to enable again.': '请先处理上述异常，再按 E 恢复控制。',
 'Focus the window, release movement keys, then press E': '请点击采集窗口，松开运动键，再按 N 开始或 E 调整。',
 'Save or discard the previous episode first': '上一条还未处理，请先按回车保存或退格丢弃。',
 'Press E in the focused window, then press N': '请点击窗口，先开启控制，再开始录制。',
 'Press P before saving': '请先结束录制，再保存。',
 'No pending episode': '当前没有等待保存的片段。',
 'Arm left CAN command mode': '机械臂离开了 CAN 控制模式，已停止运动。',
 'Gripper enable feedback missing': '未收到夹爪使能反馈。',
 'Missing or stale motor-enable feedback': '电机使能反馈缺失或超时。',
 'One or more arm motors are disabled': '部分机械臂电机未使能。',
 'Arm enable feedback timed out': '等待机械臂使能反馈超时。',
 'CAN control-mode feedback timed out': '等待 CAN 控制模式确认超时。',
 'Press E locally to enable the arm': '请先在窗口中开启机械臂控制。',
 'Gripper feedback outside calibrated endpoints': '夹爪开度反馈超出了标定范围。',
 'No valid command within the measured-position tracking bound': '当前位置与可用目标相距过大，已停止运动。',
 'Control interval exceeds watchdog': '控制循环响应超时，已停止运动。',
 'Control watchdog expired; motion stopped': '控制循环响应超时，已停止运动。',
 'Target exceeds configured Cartesian workspace': '目标超出了工作空间。',
 'Feedback is too old to label a new command': '机械臂反馈超时，已暂停发送指令。',
 'CAN command latency exceeds synchronization limit': '指令发送延迟过大，已停止录制。',
 'Return path exceeds configured Cartesian workspace': '回位路径超出了工作空间。',
 'Timed out returning to start pose; motion stopped': '回位超时，运动已停止，片段仍保留。',
 'Arm moved away from the bounded return path': '机械臂偏离了回位路径，已停止。',
 'Arm was stopped during return': '回位已中止。',
 'Feedback became stale before return command': '回位期间反馈超时，运动已停止。',
 'Arm moved while closing the gripper': '闭合夹爪时关节发生了意外移动，已停止。',
 'Gripper moved away from the closing target': '夹爪偏离闭合目标，已停止。',
 'Gripper closure was stopped': '夹爪闭合已中止。',
 'Feedback became stale while closing gripper': '闭合夹爪时反馈超时，已停止。',
 'Gripper closure timed out; check for an object between the fingers': '夹爪闭合超时，请检查指间是否有物体阻挡。',
 'Camera pair timestamps exceed synchronization limit': '两路相机的画面不同步。',
 'Timed out waiting for both cameras': '等待相机画面超时。',
 'Pose CAN components are more than 50 ms apart': '末端姿态反馈的时间差超过 50 毫秒。',
 'Joint/gripper CAN components are more than 50 ms apart': '关节和夹爪反馈的时间差超过 50 毫秒。',
 'EEF ready': '末端控制已就绪',
 'EEF hold': '末端保持当前位置',
 'IK blocked: reach/tracking/limit/time budget; holding bounded target': '当前方向暂不可达，保持位置；可换方向调整。',
}


def chinese(text):
    text = str(text)
    if text in MESSAGES:
        return MESSAGES[text]
    if text.startswith('CONTROL ERROR: '):
        return '控制异常：' + chinese(text.removeprefix('CONTROL ERROR: ').split('; stop feedback:')[0])
    match = re.fullmatch(r'Saved and validated episode (\d+)\. Press N for next episode\.', text)
    if match:
        return f'第 {int(match[1]) + 1} 条已保存并通过校验。按 N 开始下一条。'
    if text.startswith('Cannot save: '):
        return '保存失败，片段仍保留。详细原因请查看终端；可重试保存或按退格丢弃。'
    if text.startswith('Abnormal arm status: '):
        try:
            status = ast.literal_eval(text.split(': ', 1)[1])
            return f"机械臂状态异常：状态码 {status['arm_status']}，错误码 {status['err_code']}，控制模式 {status['ctrl_mode']}。"
        except (ValueError, SyntaxError, KeyError, TypeError):
            return '机械臂状态异常，请查看终端的详细状态码。'
    if text.startswith('EEF | step '):
        return '末端运动中（相对夹爪坐标系）' if 'in tool_frame' in text else '末端运动中（相对基座坐标系）'
    for prefix, label in [('Missing CAN feedback:', '缺少机械臂反馈'),
                          ('Stale CAN feedback:', '机械臂反馈超时'),
                          ('CAN send failed:', 'CAN 指令发送失败'),
                          ('Gripper fault:', '夹爪故障'),
                          ('Gripper opening is outside configured geometry:', '夹爪开度反馈超出有效范围'),
                          ('Measured joints outside configured limits:', '实测关节角超出配置范围'),
                          ('Sampling interval out of range:', '录制采样间隔异常')]:
        if text.startswith(prefix):
            return label + '，请查看终端中的详细数值。'
    for prefix, name in [('image2: ', '腕部相机'), ('image: ', '外部相机')]:
        if text.startswith(prefix):
            detail = text[len(prefix):]
            reasons = [('stale image', '画面超时'), ('no image', '暂无画面'),
                       ('capture process exited', '采集进程已退出'), ('Camera disconnected', '连接中断'),
                       ('frame was already used', '画面没有更新'), ('repeated image content', '画面连续重复'),
                       ('robot-camera skew', '与机械臂反馈不同步'), ('camera capture gap', '采集间隔过大')]
            for token, reason in reasons:
                if token in detail:
                    return name + reason + '，请检查设备连接。'
            return name + '异常，详细原因请查看终端。'
    if any('\u4e00' <= c <= '\u9fff' for c in text):
        return text
    return '发生异常或收到设备提示，详细信息请查看终端。'


def task_text(task):
    return {'Pick up the orange and place it in the box': '拿起橙子并放入盒子',
            'Pick and place': '抓取并放置',
            'Pick up the block and place it in the box': '拿起积木并放入盒子'}.get(task, task)
