import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import observation
from pi05_train.configure_recap import configure
import pyarrow.parquet as pq
from piper_pi05.dataset_writer import DatasetWriter, atomic_json
from piper_pi05.rollout import PolicyRollout


def test_rlinf_collection_replans_after_five_actions(config, monkeypatch):
    def predict(obs):
        actions = obs["state"] + np.arange(10)[:, None]
        return actions, 0.

    server = SimpleNamespace(checkpoint="test-policy", action_steps=10, predict=predict)
    monkeypatch.setattr("piper_pi05.rlinf_client.RLinfClient", lambda url, fps: server)
    now = 0.
    monkeypatch.setattr("piper_pi05.rollout.time", SimpleNamespace(monotonic=lambda: now))
    frames = {name: SimpleNamespace(rgb=np.zeros((8, 8, 3), np.uint8)) for name in config["cameras"]}
    rollout = PolicyRollout.from_server("http://localhost", config, "move the slider")
    try:
        state = np.zeros(7)
        assert rollout.desired(state, frames, "move the slider") is None
        rollout.future.result(timeout=2)
        for tick in range(10):
            now = tick / 50
            np.testing.assert_array_equal(rollout.desired(state, frames, "move the slider"), state + tick // 2)
            assert rollout.future is None
        now = .2
        state = np.full(7, 20.)
        assert rollout.desired(state, frames, "move the slider") is None
        rollout.future.result(timeout=2)
        np.testing.assert_array_equal(rollout.desired(state, frames, "move the slider"), state)
    finally:
        rollout.close()


def test_mode_change_discards_inflight_actions():
    started, release = threading.Event(), threading.Event()
    calls = []
    def predict(state, frames, task):
        calls.append(task)
        started.set()
        release.wait(3)
        return np.full((2, 7), len(calls) / 10)

    rollout = PolicyRollout("source", predict, 10, 2)
    try:
        state = np.zeros(7)
        assert rollout.desired(state, {}, "previous task") is None
        assert started.wait(1)
        stale = rollout.future
        rollout.reset()
        release.set()
        stale.result(timeout=2)
        assert rollout.desired(state, {}, "current task") is None
        rollout.future.result(timeout=2)
        np.testing.assert_array_equal(rollout.desired(state, {}, "current task"), np.full(7, .2))
        assert calls == ["previous task", "current task"]
    finally:
        release.set()
        rollout.close()


def test_recorded_failures_and_corrections_reach_policy_training(config, tmp_path):
    writer = DatasetWriter(config)
    names = ["push the slider", "open the drawer"]
    try:
        for ep in range(4):
            journal = writer.new_episode(names[ep % 2])
            if ep != 0:
                journal.meta["policy_checkpoint"] = "previous-policy"
            atomic_json(journal.path / "episode.json", journal.meta)
            for t in range(6):
                item = observation(t, offset=ep)
                item.robot.joints += .003 * (ep + t)
                item.robot.joints[2] -= .006 * (ep + t)
                item.robot.opening_m -= .001 * (ep + t)
                item.state = np.float32([*item.robot.joints, item.robot.opening_m / .1])
                item.action = item.state.copy()
                item.is_human_intervention = ep == 2 and 1 <= t < 3
                journal.append(item)
            journal.stop()
            writer.queue_outcome(journal.path, success=ep != 2)
        writer.close()
        writer = DatasetWriter(config)
        assert writer.flush_batch()["episodes"] == 4
        root = writer.root
    finally:
        writer.close()

    run = tmp_path / "round"
    configure(root, run, validation=[3])
    catalog = json.loads((run / "round.json").read_text())
    assert [r["type"] for r in catalog["train"]] == ["sft", "rollout"]
    assert [r["directory"] for r in catalog["eval"]] == ["eval_rollout"]
    table = pq.read_table(run / "train_rollout/data/chunk-000/episode_000001.parquet")
    assert catalog["fps"] == 25
    assert json.loads((run / "train_rollout/meta/info.json").read_text())["fps"] == 25
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(6) / 25)
    assert table["frame_index"].to_pylist() == list(range(6))
    assert table["is_success"].to_pylist() == [False] * 6
    assert table["is_human_intervention"].to_pylist() == [False, True, True, False, False, False]
    assert table["image"][0].as_py()["bytes"] != table["wrist_image"][0].as_py()["bytes"]
    task_by_id = {r["task_index"]: r["task"] for r in
                  map(json.loads, (run / "train_rollout/meta/tasks.jsonl").read_text().splitlines())}
    assert task_by_id[table["task_index"][0].as_py()] == names[0]
    assert json.loads((run / "norm_stats.json").read_text())["norm_stats"].keys() == {"state", "actions"}
    with pytest.raises(ValueError, match="conflicts"):
        configure(root, tmp_path / "unused", successful_demos=True)


def test_recorder_switches_action_source_and_logs_executed_target(config):
    from piper_pi05.dataset_writer import read_rows
    from test_recorder import setup

    recorder, keys = setup(config)
    recorder.rollout = PolicyRollout("checkpoint", lambda state, frames, task: np.tile(state, (2, 1)), config["fps"], 2)
    try:
        recorder.enable(keys)
        recorder.start("turn the dial", keys)
        recorder.tick(keys)
        recorder.toggle_intervention()
        keys.event("down", "w")
        # Advance to the next dataset sample.
        import time
        time.sleep(1 / config["fps"])
        recorder.tick_index = config["control_hz"] // config["fps"]
        _, _, obs = recorder.tick(keys)
        np.testing.assert_array_equal(obs.action, recorder.robot.last_command.target)
        keys.event("up", "w")
        recorder.toggle_intervention()
        recorder.halt()
        rows = read_rows(recorder.episode.path)
        assert [row["is_human_intervention"] for row in rows] == [False, True]
        assert recorder.episode.meta["policy_checkpoint"] == "checkpoint"
        np.testing.assert_array_equal(rows[1]["action"], obs.action)
    finally:
        recorder.close()
