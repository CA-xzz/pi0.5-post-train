import json
from http.server import HTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from pi05_train.recap import ConditionedProcessor, read_outcomes
from pi05_train.rlinf_checkpoint import ASSET_ID, PRESET, REVISION, package
from pi05_train.rlinf_serve import env_observation, handler
from piper_pi05.rlinf_client import observation, RLinfClient


def test_legacy_policy_prompt_and_annotations():
    assert ConditionedProcessor(dict)({"task": ["a", "b"]})["task"] == [
        "a Advantage: positive", "b Advantage: positive"]
    manifest = {"episode_lengths": {"0": 3}, "dataset_sha256": "abc"}
    with pytest.raises(ValueError, match="digest"):
        read_outcomes({"approved_demo_sha256": "changed"}, manifest)


def test_cfg_protocol_on_live_client():
    def predict(obs):
        batch = env_observation(obs)
        assert batch["task_descriptions"] == ["turn the dial"]
        assert batch["wrist_images"][0, 1, 1, 1] == 37
        return np.tile(batch["states"].numpy(), (10, 1))

    meta = dict(interface="piper-rlinf-v1", fps=25, action_representation="joint_absolute",
                action_steps=10, checkpoint="trained", guidance_scale=1.3)
    with HTTPServer(("127.0.0.1", 0), handler(predict, meta)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            client = RLinfClient(f"http://127.0.0.1:{server.server_port}")
            with pytest.raises(ValueError, match="Incompatible"):
                RLinfClient(f"http://127.0.0.1:{server.server_port}", fps=10)
            frames = {key: SimpleNamespace(rgb=np.full((8, 8, 3), fill, np.uint8))
                      for key, fill in (("image", 20), ("image2", 37))}
            state = np.arange(7, dtype=np.float32)
            out, _ = client.predict(observation(state, frames, "turn the dial"))
            np.testing.assert_array_equal(out, np.tile(state, (10, 1)))
            assert client.scale == 1.3
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("round_meta, expected_fps", [({"fps": 25}, 25), ({}, 10)])
def test_native_checkpoint_keeps_cfg_settings_and_statistics(tmp_path, round_meta, expected_fps):
    import torch
    import yaml
    run = tmp_path / "round"
    step = run / "cfg/checkpoints/global_step_7"
    saved = step / "actor/model_state_dict"
    saved.mkdir(parents=True)
    torch.save({"example": torch.tensor(1)}, saved / "full_weights.pt")
    (run / "norm_stats.json").write_text('{"norm_stats": {}}')
    openpi = dict(config_name=PRESET, unconditional_prob=.1, positive_only_conditional=True)
    (run / "round.json").write_text(json.dumps(round_meta))
    (run / "cfg.yaml").write_text(yaml.safe_dump(dict(actor={"model": {"openpi": openpi}},
        runner={"logger": {"log_path": str(run), "experiment_name": "cfg"}})))
    out = tmp_path / "policy"
    package(step, run, out)
    meta = json.loads((out / "piper_rlinf.json").read_text())
    assert meta["fps"] == expected_fps
    assert meta["openpi"] == openpi and meta["rlinf_revision"] == REVISION
    assert (out / ASSET_ID / "norm_stats.json").read_bytes() == (run / "norm_stats.json").read_bytes()
    assert (out / "model_state_dict/full_weights.pt").read_bytes() == (saved / "full_weights.pt").read_bytes()


@pytest.mark.skipif("RLINF_ROOT" not in os.environ, reason="requires the pinned upstream Hydra recipes")
def test_critic_and_cfg_share_stage_settings(tmp_path):
    from omegaconf import OmegaConf
    from pi05_train.rlinf_recap import settings, upstream

    root = upstream()
    (tmp_path / "round.json").write_text(json.dumps({
        "train": [{"directory": "train_rollout", "type": "rollout"}], "eval": [],
    }))
    (tmp_path / "returns.yaml").write_text("data: {gamma: 0.97}")
    args = SimpleNamespace(stage="value", override=["+data.return_min=-400"], gemma=tmp_path, siglip=tmp_path)
    value = settings(args, root, tmp_path)
    assert value.data.gamma == .97 and value.actor.model.num_bins == 201
    assert value.runner.val_check_interval == -1
    OmegaConf.save(value, tmp_path / "value.yaml", resolve=True)
    args.stage, args.override = "advantages", []
    args.value_checkpoint = tmp_path / "value/checkpoints/global_step_1/actor/model_state_dict"
    args.value_checkpoint.mkdir(parents=True)
    (args.value_checkpoint / "full_weights.pt").touch()
    advantages = settings(args, root, tmp_path)
    assert advantages.data.gamma == .97 and advantages.data.return_min == -400
    assert advantages.data.advantage_lookahead_step == 25 and advantages.advantage.positive_quantile == .3
    args.override = ["data.advantage_lookahead_step=10"]
    assert settings(args, root, tmp_path).data.advantage_lookahead_step == 10
    args.override = ["data.gamma=0.8"]
    with pytest.raises(ValueError, match="data.gamma"):
        settings(args, root, tmp_path)
    args.stage, args.override = "cfg", []
    args.policy_checkpoint = tmp_path / "initial_policy"
    stats = args.policy_checkpoint / ASSET_ID
    stats.mkdir(parents=True)
    (tmp_path / "norm_stats.json").write_text("{}")
    (stats / "norm_stats.json").write_text("{}")
    cfg = settings(args, root, tmp_path)
    assert cfg.actor.model.openpi.positive_only_conditional
    assert cfg.actor.model.openpi.unconditional_prob == .1 and cfg.actor.model.openpi.action_chunk == 10
    (stats / "norm_stats.json").write_text("changed")
    with pytest.raises(ValueError, match="normalization"):
        settings(args, root, tmp_path)


@pytest.mark.skipif("RLINF_ROOT" not in os.environ, reason="requires the pinned upstream checkout and Hydra")
def test_real_rlinf_returns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pi05_train.rlinf_recap import upstream
    assert upstream().is_dir()
    data = tmp_path / "train_rollout"
    (data / "meta").mkdir(parents=True)
    (data / "data").mkdir()
    (data / "meta/tasks.jsonl").write_text('{"task_index":0,"task":"turn dial"}\n{"task_index":1,"task":"move slider"}\n')
    (data / "meta/info.json").write_text('{"features":{}}')
    (tmp_path / "round.json").write_text(json.dumps({"train": [{"directory": data.name, "type": "rollout"}],"eval":[]}))
    pq.write_table(pa.table({"episode_index": [0,0,1,1], "frame_index":[0,1,0,1],
                             "task_index":[1,1,0,0], "is_success":[True,True,False,False]}), data/"data/episodes.parquet")
    subprocess.run([sys.executable, "-m", "pi05_train.rlinf_recap", "returns", "--run-dir", str(tmp_path)], check=True)
    sidecar = pq.read_table(data / "meta/returns_piper.parquet")
    assert sidecar["return"].to_pylist() == [-1.,0.,-301.,-300.]
    assert sidecar["prompt"].to_pylist() == ["move slider","move slider","turn dial","turn dial"]
