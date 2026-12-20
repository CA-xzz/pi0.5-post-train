#!/usr/bin/env python3
"""Live observation preview; --execute additionally allows local E-key activation."""
import argparse
from piper_pi05.inference_args import add_policy_paths, policy_paths
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from piper_pi05.config import load_config
from piper_pi05.control import state_vector, JointJog
from piper_pi05.policy_control import bounded_policy_target, require_start_pose
from piper_pi05.rtc_control import (RTCActionTimeline, DEFAULT_REFINER_STEPS,
                                    DEFAULT_BLEND_STEPS, validate_rtc_settings)
from piper_pi05.start_pose import motion_session
from piper_pi05.robot import PiperRobot
from piper_pi05.cameras import CameraManager
from piper_pi05.teleop import Watchdog, exit_signals

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config/keyboard.yaml")
    parser.add_argument("--task", required=True)
    parser.add_argument("--execute", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rtc", dest="rtc_mode", action="store_const", const="guided", help="Alias for --rtc-mode guided")
    modes.add_argument("--rtc-mode", choices=("off", "guided", "trained"))
    parser.set_defaults(rtc_mode="off")
    parser.add_argument("--rtc-refiner-steps", type=int, default=DEFAULT_REFINER_STEPS,
                        help="Request the next chunk when remaining actions reach this threshold (1-49)")
    parser.add_argument("--rtc-blend-steps", type=int, default=DEFAULT_BLEND_STEPS,
                        help="Guided mode only: number of leading actions guided towards the previous chunk (1-50)")
    parser.add_argument("--backend", choices=("eager", "cuda-graph", "cuda-graph-simplified"), default="eager")
    parser.add_argument("--headless", action="store_true", help="Read-only preview without a window")
    parser.add_argument("--seconds", type=float, default=60., help="Maximum session duration")
    add_policy_paths(parser, server=True)
    parser.add_argument("--start-pose", type=Path, default=ROOT/"config/start_pose.json")
    args = parser.parse_args()
    if not args.task.strip():
        parser.error("--task requires a nonempty task instruction")
    args.rtc = args.rtc_mode != "off"
    trained = args.rtc_mode == "trained"
    try:
        validate_rtc_settings(args.rtc_refiner_steps, args.rtc_blend_steps)
    except ValueError as error:
        parser.error(str(error))
    if args.execute and args.headless:
        parser.error("Execution requires the local keyboard window")
    if not 0 < args.seconds <= 300:
        parser.error("Session duration must be in (0,300] seconds")
    config = load_config(args.config)
    fps = config["fps"]
    execution_steps = 5
    chunk_duration = execution_steps / fps
    # Keep heavy CUDA/model imports out of spawned camera-process initialization.
    if args.policy_server:
        if args.rtc or args.backend != "eager" or args.base_dir:
            parser.error("Server mode uses the RLinf CFG sampler; local RTC, backend and base-dir options do not apply")
        from piper_pi05.rlinf_client import RLinfClient, observation as make_observation
        model = RLinfClient(args.policy_server, fps)
    else:
        from piper_pi05.finetuned import PiperPolicy, make_observation
        model = PiperPolicy(**policy_paths(args), rtc_mode=args.rtc_mode, backend=args.backend,
                            rtc_blend_steps=args.rtc_blend_steps, expected_fps=fps)
    if trained and args.rtc_refiner_steps < model.max_delay:
        parser.error("RTC refiner must cover the maximum trained delay")
    robot = PiperRobot(config["robot"])
    cameras = CameraManager(config["cameras"], config["camera_output_size"], config["sync"])
    jog = JointJog(config["teleop"])
    watchdog = Watchdog(robot, config["teleop"]["watchdog_s"])
    initial_joints = json.loads(args.start_pose.read_text())["joints_rad"]
    executor = ThreadPoolExecutor(max_workers=1)
    logdir = ROOT/"reports/inference/live"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    logpath = logdir/f"live_{model.checkpoint.name}_{stamp}.jsonl"
    summary = {"checkpoint":str(model.checkpoint), "backend":args.backend, "mode":"local_keyboard_execution" if args.execute else "read_only_preview",
               "rtc":args.rtc,"rtc_mode":args.rtc_mode,"rtc_guided_predictions":0,"rtc_trained_predictions":0,"rtc_skipped_steps":0,
               "robot_connected":False,"motion_commands":0,"predictions":0,"log":str(logpath),"status":"STARTING"}
    summary["rtc_parameters"] = ({"refiner_steps":args.rtc_refiner_steps,
                                  "blend_steps":args.rtc_blend_steps,
                                  "prefix_attention_schedule":"LINEAR",
                                  "max_guidance_weight":10.0} if args.rtc else None)
    if trained:
        summary["rtc_parameters"] = {"refiner_steps": args.rtc_refiner_steps, "max_delay": model.max_delay}
    ui = None
    future = None
    generation = 0
    future_generation = None
    future_started = None
    future_delay = None
    future_prefix_length = None
    chunk = None
    next_inference = 0.
    latest_frames = None
    latest_action = None
    status = "READ ONLY" if not args.execute else "DISARMED: E enables, SPACE stops"
    prediction_seconds = None
    timeline = RTCActionTimeline(fps=fps, refiner_steps=args.rtc_refiner_steps)
    rtc_request = None
    delay_limit = model.max_delay if trained else min(fps - 1, args.rtc_blend_steps - 1)
    delay_steps = min(4, delay_limit)
    ownership = ExitStack()
    try:
        ownership.enter_context(motion_session(config))
        with exit_signals(), logpath.open("x") as log:
            if not args.headless:
                import pygame
                pygame.init()
                ui = pygame
                screen = ui.display.set_mode((900,390))
                ui.display.set_caption(f"Piper pi0.5 - step {model.checkpoint.name}")
                font = ui.font.Font(None,24)
            # Initialize CUDA kernels on the same worker that will serve live
            # requests, before connecting hardware or applying the runtime timeout.
            warm_frames = {name:SimpleNamespace(rgb=np.zeros((256,256,3),dtype=np.uint8))
                           for name in ("image","image2")}
            warm_observation = make_observation(np.r_[initial_joints,0.],warm_frames,args.task)
            summary["warmup_seconds"] = []
            warm_prefix = None
            for _ in range(2):
                if args.rtc:
                    _, normalized, seconds = executor.submit(model.predict_rtc,warm_observation,warm_prefix,delay_steps).result(timeout=120)
                    warm_prefix = normalized[5:]
                else:
                    _, seconds = executor.submit(model.predict,warm_observation).result(timeout=120)
                summary["warmup_seconds"].append(seconds)
            cameras.start()
            robot.connect()
            summary["robot_connected"] = True
            watchdog.start()
            begin = previous_tick = time.monotonic()
            previous = state_vector(robot.read_sample(),config["robot"])
            quit_requested = False
            last_display = 0.
            while time.monotonic()-begin < args.seconds and not quit_requested:
                now = time.monotonic()
                dt, previous_tick = now-previous_tick, now
                watchdog.check()
                sample = robot.read_sample()
                state = state_vector(sample,config["robot"])
                if ui:
                    for event in ui.event.get():
                        focus_lost = event.type == getattr(ui,"WINDOWFOCUSLOST",-1)
                        stop = event.type == ui.KEYDOWN and event.key in (ui.K_SPACE,ui.K_ESCAPE,ui.K_q)
                        if event.type == ui.QUIT or focus_lost or stop:
                            robot.hold()
                            generation += 1
                            chunk = None
                            timeline.clear()
                            status = "STOPPED: E enables" if args.execute else "READ ONLY"
                            if event.type == ui.QUIT or (stop and event.key in (ui.K_ESCAPE,ui.K_q)):
                                quit_requested = True
                        if event.type == ui.KEYDOWN and event.key == ui.K_e and args.execute and ui.key.get_focused():
                            if not robot.armed:
                                require_start_pose(state,initial_joints)
                                jog.validate_state(state)
                                with robot.control_lock:
                                    watchdog.beat()
                                    robot.enable(prepare_target=jog.bounded_hold)
                                    watchdog.beat()
                                previous_tick = time.monotonic()
                                dt = 1/config["control_hz"]
                                generation += 1
                                chunk = None
                                timeline.clear()
                                previous = state.copy()
                                next_inference = 0.
                                status = "ENABLED: SPACE stops"
                if quit_requested:
                    break
                if future is not None and future.done():
                    if args.rtc:
                        actions, normalized, prediction_seconds = future.result()
                    else:
                        actions, prediction_seconds = future.result()
                    age = time.monotonic()-future_started
                    if age > 1.:
                        raise RuntimeError(f"Inference exceeded 1 second ({age:.3f}s)")
                    latest_action = actions[0]
                    summary["predictions"] += 1
                    skipped = None
                    if args.rtc:
                        skipped = timeline.merge(actions, normalized, rtc_request, time.monotonic(),
                                                 max_delay=delay_limit if trained else None)
                        conditioned = rtc_request.prefix is not None
                        summary[f"rtc_{args.rtc_mode}_predictions"] += int(conditioned and skipped is not None)
                        summary["rtc_skipped_steps"] += skipped or 0
                        # Cover measured latency plus one action tick; the hard
                        # one-second response limit remains independently active.
                        delay_steps = min(delay_limit, max(1, int(np.ceil(age * fps)) + 1))
                    log.write(json.dumps({"time":time.time(),"prediction_seconds":prediction_seconds,
                                          "backend":args.backend,"rtc_inference_delay":future_delay,
                                          "rtc_prefix_length":future_prefix_length,
                                          "rtc_refiner_steps":args.rtc_refiner_steps if args.rtc else None,
                                          "rtc_blend_steps":args.rtc_blend_steps if args.rtc_mode == "guided" else None,
                                          "armed":robot.armed,"first_five_actions":actions[:5].tolist(),
                                          "rtc":args.rtc,"rtc_mode":args.rtc_mode,"rtc_guided":bool(args.rtc_mode == "guided" and rtc_request.prefix is not None),
                                          "rtc_skipped_steps":skipped,
                                          "observation_state":future_state.tolist()})+"\n")
                    log.flush()
                    if not args.rtc and robot.armed and generation == future_generation:
                        chunk = (actions[:execution_steps],time.monotonic())
                    future = None
                    if not args.rtc:
                        next_inference = time.monotonic() + (chunk_duration if not robot.armed else 0.)
                if chunk is not None and now-chunk[1] >= chunk_duration:
                    chunk = None
                if (future is None and chunk is None
                        and (timeline.ready_to_request(time.monotonic()) if args.rtc
                             else time.monotonic() >= next_inference)):
                    latest_frames = cameras.sample(sample.timestamp)
                    observation = make_observation(state,latest_frames,args.task)
                    future_state = state.copy()
                    future_generation, future_started = generation, time.monotonic()
                    if args.rtc:
                        rtc_request = timeline.request(future_started)
                        future_delay = delay_steps if rtc_request.prefix is not None else 0
                        future_prefix_length = 0 if rtc_request.prefix is None else len(rtc_request.prefix)
                        future = executor.submit(model.predict_rtc,observation,rtc_request.prefix,future_delay)
                    else:
                        future = executor.submit(model.predict,observation)
                if future is not None and time.monotonic()-future_started > 1.:
                    raise RuntimeError("Inference response timed out")
                rtc_target = timeline.target(time.monotonic()) if args.rtc else None
                if robot.armed:
                    if args.rtc and rtc_target is not None:
                        desired = rtc_target
                    elif chunk is None:
                        desired = np.r_[state[:6], previous[6]]
                    else:
                        index = min(len(chunk[0]) - 1, max(0, int((time.monotonic() - chunk[1]) * fps)))
                        desired = chunk[0][index]
                    command = bounded_policy_target(desired,state,previous,max(dt,1e-6),config["teleop"],robot.forward_position)
                    robot.send_target(command)
                    previous = command
                    summary["motion_commands"] += 1
                else:
                    previous = state.copy()
                watchdog.beat()
                if ui and time.monotonic()-last_display >= .1:
                    screen.fill((25,28,32))
                    if latest_frames:
                        for i,name in enumerate(("image","image2")):
                            surface = ui.surfarray.make_surface(latest_frames[name].rgb.transpose(1,0,2))
                            screen.blit(surface,(10+i*270,10))
                    lines = [f"Checkpoint: {model.checkpoint.name} | RTC: {args.rtc_mode}",status,"E: enable | SPACE: stop | ESC: exit",
                             f"Predictions: {summary['predictions']}",f"Latency: {prediction_seconds or 0:.3f}s"]
                    for i,line in enumerate(lines):
                        screen.blit(font.render(line,True,(235,235,235)),(555,15+i*32))
                    timing = (f"RTC: refiner {args.rtc_refiner_steps} remaining | blend {args.rtc_blend_steps} steps" if args.rtc else
                              f"First {execution_steps} actions executed at {fps} Hz; hold while replanning")
                    if trained:
                        timing = f"Trained RTC: {delay_steps} prefix steps, maximum {delay_limit}"
                    screen.blit(font.render(timing,True,(235,235,235)),(10,295))
                    ui.display.flip()
                    last_display = time.monotonic()
                time.sleep(max(0.,1/config["control_hz"]-(time.monotonic()-now)))
            summary["status"] = "PASS"
    except BaseException as error:
        summary["status"] = "STOPPED" if isinstance(error,KeyboardInterrupt) else "ERROR"
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        cleanup_errors = []
        for close in (robot.hold, watchdog.close, cameras.close, robot.disconnect):
            try:
                close()
            except Exception as error:
                cleanup_errors.append(f"{type(error).__name__}: {error}")
        ownership.close()
        executor.shutdown(wait=True,cancel_futures=True)
        if ui:
            ui.quit()
        if cleanup_errors:
            summary["cleanup_errors"] = cleanup_errors
            summary["status"] = "ERROR"
        logpath.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
