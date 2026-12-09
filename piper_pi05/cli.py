import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from .cameras import CameraManager
from .config import load_config, validate_config
from .dataset_writer import DatasetWriter, atomic_json, read_json
from .mock_hardware import MockRobot
from .recorder import Recorder
from .robot import PiperRobot
from .teleop import KeyboardState, Watchdog, MOTION_KEYS, exit_signals
from .types import HardwareError


def hardware(config, mock=False):
    robot = MockRobot(config['robot']) if mock else PiperRobot(config['robot'])
    return robot, CameraManager(config['cameras'], config['camera_output_size'], config['sync'])


def configure(args):
    config = load_config(args.config)
    if args.dataset_root:
        config['dataset_root'] = args.dataset_root
    config['source'] = 'mock' if args.mock else 'hardware'
    if getattr(args, 'control_mode', None):
        config['teleop']['mode'] = args.control_mode
    for option, key in [('translation_speed', 'translation_speed_m_s'), ('rotation_speed', 'rotation_speed_rad_s')]:
        if getattr(args, option, None) is not None:
            config['teleop'][key] = getattr(args, option)
    if getattr(args, 'joint_speed', None) is not None:
        config['teleop']['joint_speed_rad_s'] = args.joint_speed
    if getattr(args, 'gripper_effort', None) is not None:
        config['robot']['gripper_effort_nm'] = args.gripper_effort
    if args.mock:
        if not args.dataset_root:
            config['dataset_root'] = f"datasets/mock_{config['teleop']['mode']}_absolute"
        for name in config['cameras']:
            config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 640, 'height': 480, 'fps': 30}
    validate_config(config)
    return config


def inspect_hardware(args, config):
    import importlib.metadata
    import subprocess
    result = {"motion_commands_sent": False,
              "python": sys.version.split()[0],
              "packages": {name: importlib.metadata.version(name) for name in ("lerobot", "piper-sdk", "numpy", "scipy", "pygame")},
              "video_devices": {str(p.parent.name): p.read_text().strip() for p in Path("/sys/class/video4linux").glob("*/name")},
              "stable_camera_paths": [str(p) for p in Path("/dev/v4l/by-id").glob("*")],
              "can": subprocess.run(["ip", "-details", "link", "show", "type", "can"], capture_output=True, text=True).stdout}
    robot, cameras = hardware(config, args.mock)
    try:
        robot.connect()
        result["robot"] = {"ok": True, "status": robot.get_robot_status(),
                           "joints_rad": robot.get_joint_positions().tolist(), "pose_si": robot.get_ee_pose().tolist(),
                           "gripper": robot.get_gripper_state()}
    except Exception as error:
        result["robot"] = {"ok": False, "error": str(error)}
    finally:
        robot.disconnect()
    try:
        cameras.start()
        time.sleep(0.15)
        frames = cameras.sample(time.monotonic(), require_new=False)
        result["cameras"] = {"ok": True, "streams": cameras.status,
                             "shapes": {n: list(f.rgb.shape) for n, f in frames.items()}}
    except Exception as error:
        result["cameras"] = {"ok": False, "error": str(error), "streams": cameras.status}
    finally:
        cameras.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
    return 0 if result["robot"]["ok"] and result["cameras"]["ok"] else 2



def collect(args, config):
    batch_size = getattr(args, 'batch_size', 20)
    if batch_size < 1:
        raise ValueError('--batch-size 必须大于零')
    if not args.task.strip():
        raise ValueError('A nonempty task description is required')
    if args.demo_episodes and not args.mock:
        raise ValueError('--demo-episodes requires --mock')
    gamepad_mode = getattr(args, 'input', 'keyboard') == 'gamepad'
    if gamepad_mode and (config['teleop']['mode'] != 'eef' or args.demo_episodes):
        raise ValueError('手柄采集使用 eef 模式；自动模拟采集请使用键盘输入模式')
    window = None
    if not args.demo_episodes:
        from .visualization import LocalWindow
        window = LocalWindow()
        window.control_mode = config['teleop']['mode']
        window.draw(lines=['正在检查机械臂与相机。' + ('本次跳过启动回位。' if getattr(args, 'no_startup_return', False)
                                                else '连接完成后自动回到起始姿态并闭合夹爪；空格／B 停止，Esc 退出。')])
    writer = None
    recorder = None
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dataset-save')
    future = None
    try:
        if gamepad_mode:
            from .gamepad import GamepadState, load_profile
            window.use_gamepad(getattr(args, 'gamepad_index', 0), load_profile(getattr(args, 'gamepad_config', None)))
            keys = GamepadState()
            keys.source_metadata = window.gamepad.metadata
        else:
            keys = KeyboardState()
        writer = DatasetWriter(config)
        robot, cameras = hardware(config, args.mock)
        recorder = Recorder(robot, cameras, writer, config)
        if getattr(args, "policy_checkpoint", None):
            from .rollout import PolicyRollout
            recorder.rollout = PolicyRollout.load(args.policy_checkpoint, args.base_dir, config, args.task)
        elif getattr(args, "policy_server", None):
            from .rollout import PolicyRollout
            recorder.rollout = PolicyRollout.from_server(args.policy_server, config, args.task)
        recorder.batch_size = batch_size
        recorder.connect()
        if args.demo_episodes:
            for episode in range(args.demo_episodes):
                recorder.enable(keys)
                keys.event('down', 'w')
                recorder.start(args.task, keys)
                deadline = time.monotonic()
                for tick in range(args.demo_frames * (config['control_hz'] // config['fps'])):
                    time.sleep(max(0, deadline - time.monotonic()))
                    if tick == args.demo_frames // 2:
                        keys.event('down', 'z')
                    if tick == args.demo_frames:
                        keys.event('up', 'z')
                        keys.event('down', 'x')
                    recorder.tick(keys)
                    deadline += 1 / config['control_hz']
                recorder.halt()
                keys.clear()
                print(f'Saved and validated episode {recorder.save()}', flush=True)
            return 0
        message = 'Release movement keys. N enables and records; E enables manual jogging.'
        queued = []
        quitting = False
        last_frames = None
        last_logged_error = None
        first_control_error = None
        startup_pending = not getattr(args, 'no_startup_return', False)

        def control_error(error):
            nonlocal message, last_logged_error, first_control_error, startup_pending
            startup_pending = False
            keys.clear()
            queued.clear()
            detail = str(error)
            try:
                recorder.halt('control_error')
            except HardwareError as stop_error:
                detail += f'; stop feedback: {stop_error}'
            current_error = f'CONTROL ERROR: {detail}'
            if first_control_error is None:
                first_control_error = current_error
            message = first_control_error
            if current_error != last_logged_error:
                print(current_error, file=sys.stderr, flush=True)
                last_logged_error = current_error

        def poll_safety():
            nonlocal quitting, message, startup_pending
            actions = window.poll(keys)
            # A stop in a batch wins over enable/start events in that same batch.
            if any(action in ('halt', 'quit', 'stop') for action in actions):
                was_startup = startup_pending
                startup_pending = False
                queued.clear()
                keys.clear()
                quitting = quitting or 'quit' in actions
                try:
                    reason = 'quit' if quitting else 'focus_lost' if not keys.focused else 'operator_stop'
                    recorder.halt(reason)
                    message = 'Stopped. Focus window + N returns to start; Enter saves; Backspace discards.'
                    if was_startup:
                        message = '启动回位已取消，尚未录制。可退出后重新打开窗口回位。'
                except HardwareError as error:
                    control_error(error)
            else:
                for action in actions:
                    if action == 'intervention':
                        recorder.toggle_intervention()
                        if recorder.rollout is not None and recorder.recording:
                            message = '人工接管中，Tab 恢复策略。' if recorder.intervening else '策略执行中，Tab 人工接管。'
                    else:
                        queued.append(action)

        deadline = time.monotonic()
        draw_deadline = deadline

        def finish_and_return(*, startup=False, discarded=False):
            nonlocal message, quitting, draw_deadline, last_frames, first_control_error
            from .start_pose import DEFAULT_POSE, load_pose, return_to_start
            if gamepad_mode and not window.gamepad.mapper.connected:
                raise ValueError('手柄已断开；重新连接并重启窗口后再回位')
            # End the episode before any return command; return motion is not demonstration data.
            recorder.halt('startup_return' if startup else 'discard_return' if discarded else 'operator_n')
            if gamepad_mode:
                keys.reset_motion()
            queued.clear()
            keys.held.intersection_update({'n'})
            target, recovery = load_pose(getattr(args, 'start_pose', None) or DEFAULT_POSE,
                                         config, mock=args.mock)
            recorder.watchdog.close()
            recorder.returning = True
            message = 'Returning to start and closing gripper. Space/Esc stops.'
            if discarded:
                message = '片段已丢弃，正在回到起始姿态并闭合夹爪。空格／B 停止，Esc 退出。'

            def return_events():
                nonlocal quitting, draw_deadline, last_frames
                actions = window.poll(keys)
                quitting = quitting or 'quit' in actions
                if quitting or not keys.focused or any(a in ('halt', 'stop') for a in actions):
                    raise HardwareError('启动回位已取消，尚未录制' if startup else
                                        '回位已取消，片段已丢弃' if discarded else 'Return cancelled; episode retained')
                if time.monotonic() >= draw_deadline:
                    sample = robot.read_sample()
                    frames = cameras.sample(sample.timestamp, require_new=False)
                    last_frames = frames
                    window.show_state(frames, sample, recorder, message, args.task)
                    draw_deadline = time.monotonic() + .05

            try:
                return_to_start(robot, config, target, recovery, on_step=return_events)
                first_control_error = None
                message = 'Returned; gripper closed. Enter saves, Backspace discards; then N starts next episode.'
                if startup:
                    message = ('启动回位完成，夹爪已归零；未在录制。按 Y 手动控制，按 A 开始录制。' if gamepad_mode else
                               '启动回位完成，夹爪已归零；未在录制。按 E 手动控制，按 N 开始录制。')
                elif discarded:
                    message = ('片段已丢弃并完成回位，夹爪已归零；未在录制。按 A 开始下一条。' if gamepad_mode else
                               '片段已丢弃并完成回位，夹爪已归零；未在录制。按 N 开始下一条。')
            finally:
                recorder.returning = False
                recorder.last_tick = None
                keys.held.intersection_update({'n'})
                if gamepad_mode:
                    keys.reset_motion()
                recorder.watchdog = Watchdog(robot, config['teleop']['watchdog_s'])
                recorder.watchdog.start()

        while not quitting:
            poll_safety()
            if startup_pending:
                # Never turn startup inputs into recording or manual motion.
                queued.clear()
                if (keys.focused and not keys.held & MOTION_KEYS
                        and getattr(keys, 'input_ready', True) and getattr(keys, 'input_neutral', True)):
                    startup_pending = False  # One attempt; a stop/fault never retries automatically.
                    try:
                        finish_and_return(startup=True)
                    except (ValueError, HardwareError, OSError) as error:
                        control_error(error)
                else:
                    message = '等待启动回位：请点击窗口，松开运动键、摇杆和扳机。空格／B 取消。'
            if future is not None and future.done():
                try:
                    result = future.result()
                    message = (f"本批 {result['episodes']} 条已写入并校验，累计 {result['total']} 条。可开始下一批。"
                               if isinstance(result, dict) else f'Saved and validated episode {result}. Press N for next episode.')
                except Exception as error:
                    if batch_size == 1 and (writer.raw_root / 'dirty.json').exists():
                        raise
                    if batch_size > 1:
                        recorder.last_result = {'state': 'batch_error', 'frames': 0}
                    message = (f'批量写入未完成，原始数据保留。按 F8／Start 重试；错误：{error}' if batch_size > 1 else
                               f'Cannot save: {error}. Backspace discards the episode.')
                    print(message, file=sys.stderr, flush=True)
                future = None
                keys.clear()
            while queued:
                action = queued.pop(0)
                if quitting:
                    break
                try:
                    if future is not None:
                        raise ValueError('Saving episode; wait for validation to finish')
                    if action == 'enable':
                        recorder.enable(keys)
                        first_control_error = None
                        message = 'Enabled. Movement keys jog; N starts recording. Space stops.'
                    elif action == 'toggle_record':
                        if recorder.recording or recorder.episode is not None:
                            finish_and_return()
                        else:
                            if (writer.raw_root / 'dirty.json').exists() or writer.queued_count >= batch_size:
                                raise ValueError('待写入队列已满或上次写入未完成，请先按 F8／Start 批量写入并校验')
                            if not robot.armed:
                                recorder.enable(keys)
                            first_control_error = None
                            recorder.start(args.task, keys)
                            message = ('策略执行中。Tab 接管或交还策略；P 停止后回车保存成功、F9 保存失败。' if recorder.rollout
                                       else 'Recording. N ends and returns to start; P/Space stops only.')
                    elif action == 'stop':
                        recorder.halt()
                        keys.clear()
                        message = 'Episode ended. Enter saves success; Backspace discards.'
                    elif action in ('save', 'save_failure'):
                        success = action == 'save'
                        if not success and recorder.rollout is None:
                            raise ValueError('F9 保存失败结果只用于策略执行采集')
                        if recorder.recording:
                            raise ValueError('Press N or P before Enter')
                        if recorder.episode is None or recorder.episode.count < 2:
                            raise ValueError('A pending episode with at least two frames is required')
                        recorder.halt()
                        keys.clear()
                        if batch_size == 1:
                            future = executor.submit(recorder.save, success)
                            message = 'Saving with official LeRobot API and validating...'
                        else:
                            count = recorder.queue_outcome(success)
                            message = f'片段已暂存 {count}/{batch_size} 条，可立即开始下一条。F8／Start 提前批量写入。'
                            if count >= batch_size:
                                future = executor.submit(recorder.flush_batch)
                                message = f'已收齐 {count} 条，正在批量写入并统一校验。'
                    elif action == 'flush_batch':
                        if recorder.recording or recorder.episode is not None:
                            raise ValueError('请先结束当前片段并确认成功或丢弃，再批量写入')
                        if not writer.queued_count and not (writer.raw_root / 'dirty.json').exists():
                            raise ValueError('没有待批量写入的片段')
                        recorder.halt()
                        keys.clear()
                        future = executor.submit(recorder.flush_batch)
                        message = '正在批量写入并统一校验，原始片段已保存在本地。'
                    elif action == 'discard':
                        recorder.discard()
                        keys.clear()
                        try:
                            finish_and_return(discarded=True)
                        except (ValueError, HardwareError, OSError) as error:
                            raise HardwareError(f'片段已丢弃，回位未完成：{error}') from error
                except ValueError as error:
                    message = str(error)
                    print(f'提示：{error}', file=sys.stderr, flush=True)
                except HardwareError as error:
                    control_error(error)
            if quitting:
                break
            if time.monotonic() >= deadline:
                try:
                    sample, frames, _ = recorder.tick(keys, before_send=poll_safety)
                    last_frames = frames
                    if time.monotonic() >= draw_deadline:
                        window.show_state(frames, sample, recorder, message, args.task, future is not None)
                        draw_deadline = time.monotonic() + .05
                except HardwareError as error:
                    control_error(error)
                    window.draw(last_frames, lines=[
                        'CONTROL ERROR | motion and recording stopped',
                        message,
                        'Images are the last available frames; feedback may be stale.',
                        'Episode retained. Enter saves success; Backspace discards; Esc exits.',
                        'Correct the reported fault before pressing E to enable again.',
                    ])
                    draw_deadline = time.monotonic() + .05
                deadline = max(deadline + 1 / config['control_hz'], time.monotonic())
            time.sleep(min(.002, max(0, deadline - time.monotonic())))
        if future is not None:
            print(f'Saved and validated episode {future.result()}')
        if writer.queued_count:
            print(f'{writer.queued_count} 条片段已暂存，尚未写入训练数据集；下次继续采集或用 recover --flush-batch 提交。', flush=True)
        return 0
    finally:
        # Stop first, including if export or UI processing raised an exception.
        try:
            if recorder:
                recorder.halt('session_closed')
        finally:
            executor.shutdown(wait=True)
            try:
                if recorder:
                    recorder.close()
                elif writer:
                    writer.close()
            finally:
                if window:
                    window.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local Piper keyboard collection: 7D joint absolute actions')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('gamepad-test', help='中文手柄输入测试，不连接机械臂或相机')
    p.add_argument('--gamepad-index', type=int, default=0)
    p.add_argument('--gamepad-config', help='松灵教程手柄参数，默认 config/gamepad_agilex.yaml')
    for command in ('save-start', 'go-start'):
        p = sub.add_parser(command, help='Save current arm posture' if command == 'save-start' else 'Enable and return to saved arm posture')
        p.add_argument('--config')
        p.add_argument('--mock', action='store_true')
        p.add_argument('--pose', help='Pose JSON file; defaults to config/start_pose.json')
        p.set_defaults(dataset_root=None)
        if command == 'go-start':
            p.add_argument('--timeout', type=float, default=60.)
    for command in ('inspect', 'collect'):
        p = sub.add_parser(command)
        p.add_argument('--config')
        p.add_argument('--mock', action='store_true')
        p.add_argument('--dataset-root')
        if command == 'inspect':
            p.add_argument('--output')
        else:
            p.add_argument('--task', required=True)
            policy = p.add_mutually_exclusive_group()
            policy.add_argument('--policy-server', help='Piper RLinf CFG server URL')
            policy.add_argument('--policy-checkpoint', help='Run the policy during recording; Tab toggles teleoperation')
            p.add_argument('--base-dir', help='Base model directory for policy rollout')
            p.add_argument('--input', choices=['keyboard', 'gamepad'], default='keyboard')
            p.add_argument('--gamepad-index', type=int, default=0)
            p.add_argument('--gamepad-config', help='松灵教程手柄参数，默认 config/gamepad_agilex.yaml')
            p.add_argument('--start-pose', help='Pose JSON for automatic return after N ends recording')
            p.add_argument('--no-startup-return', action='store_true', help='跳过启动时自动回位及夹爪归零')
            p.add_argument('--batch-size', type=int, default=20, help='确认成功后累计多少条统一写入并校验，默认 20；1 为逐条保存')
            p.add_argument('--control-mode', choices=['eef', 'joint'], help='EEF XYZ/rotation (default) or joint jog')
            p.add_argument('--translation-speed', type=float, help='EEF translation m/s, defaults to config (0.04)')
            p.add_argument('--rotation-speed', type=float, help='EEF rotation rad/s, defaults to config (0.20)')
            p.add_argument('--joint-speed', type=float, help='rad/s, defaults to config (0.25), maximum 0.5')
            p.add_argument('--gripper-effort', type=float, help='Nm, default 1.0, maximum 5')
            p.add_argument('--demo-episodes', type=int, default=0, help='Automated mock-only smoke test')
            p.add_argument('--demo-frames', type=int, default=20)
    for command in ('validate', 'visualize', 'replay', 'recover', 'check-pi05'):
        p = sub.add_parser(command)
        p.add_argument('--dataset-root', required=True)
        if command in ('visualize', 'replay'):
            p.add_argument('--episode', type=int, default=0)
        if command == 'recover':
            p.add_argument('--episode')
            group = p.add_mutually_exclusive_group()
            group.add_argument('--save-success', action='store_true')
            group.add_argument('--save-failure', action='store_true', help='保存策略执行失败的待处理片段')
            group.add_argument('--discard', action='store_true')
            group.add_argument('--flush-batch', action='store_true', help='提交已确认成功、尚未批量写入的全部片段')
    args = parser.parse_args(argv)
    try:
        with exit_signals():
            if args.command == 'gamepad-test':
                from .gamepad import test_window
                return test_window(args.gamepad_index, args.gamepad_config)
            if args.command in ('save-start', 'go-start'):
                from .start_pose import motion_session, pose_command
                config = configure(args)
                with motion_session(config, args.mock):
                    return pose_command(args, config)
            if args.command in ('inspect', 'collect'):
                if getattr(args, 'demo_episodes', 0) < 0 or getattr(args, 'demo_frames', 2) < 2:
                    raise ValueError('Demo needs nonnegative episode count and at least two frames')
                config = configure(args)
                if args.command == 'collect':
                    from .start_pose import motion_session
                    with motion_session(config, args.mock):
                        return collect(args, config)
                return inspect_hardware(args, config)
            if args.command == 'validate':
                from .validator import validate_dataset
                print(json.dumps(validate_dataset(args.dataset_root), indent=2))
            elif args.command in ('visualize', 'replay'):
                from .visualization import visualize
                visualize(args.dataset_root, args.episode)
            elif args.command == 'check-pi05':
                from .pi05 import check_interface
                print(json.dumps(check_interface(args.dataset_root), indent=2))
            elif args.command == 'recover':
                root = Path(args.dataset_root).resolve()
                raw = root.with_name(root.name + '.raw')
                interrupted = read_json(raw / 'dirty.json') if (raw / 'dirty.json').exists() else None
                writer = DatasetWriter(read_json(raw / 'manifest.json')['config'])
                try:
                    pending = writer.pending()
                    if args.flush_batch:
                        if args.episode:
                            raise ValueError('--flush-batch 不与 --episode 同时使用')
                        if interrupted and not writer.queued_count:
                            print(json.dumps({'recovered': True, 'total': writer.validated_count}, ensure_ascii=False))
                        else:
                            print(json.dumps(writer.flush_batch(), ensure_ascii=False))
                    if args.episode:
                        if args.episode not in {item['id'] for item in pending}:
                            raise ValueError('Episode is not in the pending list')
                        path = raw / 'episodes' / args.episode
                        if args.save_failure:
                            print(f'Recovered failed rollout {writer.save(path, False)}')
                        elif args.save_success:
                            print(f'Recovered episode {writer.save(path, True)}')
                        elif args.discard:
                            writer.discard(path)
                    print(json.dumps(writer.pending(), ensure_ascii=False, indent=2))
                finally:
                    writer.close()
        return 0
    except (HardwareError, ValueError, OSError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
