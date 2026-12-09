import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from pi05_train import crossfit_recap as cf
from pi05_train.rlinf_checkpoint import ASSET_ID
from pi05_train.rlinf_recap import settings


def fixture_round(run):
    catalog = {"train": [], "eval": [], "source_sha256": "test-recordings"}
    groups = {"train_sft": [0, 4, 8], "train_rollout": [1, 2, 5, 6, 7, 9, 10, 11], "eval_rollout": [3]}
    for group, ids in groups.items():
        split, kind = group.split("_")
        catalog[split].append({"directory": group, "type": kind})
        ds = run / group
        (ds / "meta").mkdir(parents=True)
        (ds / "data").mkdir()
        meta = {k: [] for k in ("episodes", "episodes_stats", "piper_episodes")}
        returns = []
        offset = 0
        for local, source in enumerate(ids):
            n = source % 3 + 2
            task = ["open drawer", "push slider"][source % 2]
            meta["episodes"].append({"episode_index": local, "tasks": [task], "length": n})
            meta["episodes_stats"].append({"episode_index": local, "stats": {}})
            meta["piper_episodes"].append(
                {
                    "episode_index": local,
                    "source_episode_index": source,
                    "success": kind == "sft" or source % 2 == 0,
                    "interventions": [[0, 1]] if source == 7 else [],
                }
            )
            table = pa.table(
                {
                    "episode_index": [local] * n,
                    "frame_index": list(range(n)),
                    "index": list(range(offset, offset + n)),
                    "task_index": [source % 2] * n,
                    "image": [bytes([source])] * n,
                }
            )
            pq.write_table(table, ds / f"data/{local}.parquet")
            returns.extend(
                dict(episode_index=local, frame_index=i, prompt=task, reward=-1.0, **{"return": float(i - n)})
                for i in range(n)
            )
            offset += n
        for name, rows in meta.items():
            (ds / f"meta/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (ds / "meta/tasks.jsonl").write_text(
            '{"task_index":0,"task":"open drawer"}\n{"task_index":1,"task":"push slider"}\n'
        )
        cf.write_json(
            ds / "meta/info.json",
            {
                "data_path": "data/{episode_index}.parquet",
                "chunks_size": 1000,
                "total_frames": offset,
                "total_episodes": len(ids),
            },
        )
        pq.write_table(pa.Table.from_pylist(returns[::-1]), ds / "meta/returns_piper.parquet")
    cf.write_json(run / "round.json", catalog)
    (run / "returns.yaml").write_text("data: {gamma: 1.0, failure_reward: -300.0}")
    return catalog


def test_episode_stratification_and_reward_range(tmp_path):
    rows = cf.episodes(tmp_path, fixture_round(tmp_path))
    folds = cf.split_folds(rows, 5, 8)
    assert folds == cf.split_folds(rows[::-1], 5, 8)
    assert folds != cf.split_folds(rows, 5, 7)
    assert sorted(ep.source for f in folds for ep in f) == [i for i in range(12) if i != 3]
    for key in {(ep.kind, ep.success, ep.intervened) for ep in rows}:
        counts = [sum((ep.kind, ep.success, ep.intervened) == key for ep in f) for f in folds]
        assert max(counts) - min(counts) <= 1
    assert cf.return_bounds(1.0, -300.0, 5) == (-304.0, 0.0)
    assert cf.return_bounds(0.5, -300.0, 5) == (-300.0, 0.0)
    with pytest.raises(ValueError, match="training episode count"):
        cf.split_folds(rows, len(rows) + 1, 0)


@pytest.mark.skipif("RLINF_ROOT" not in os.environ, reason="requires pinned upstream Hydra recipes")
def test_crossfit_resume_and_global_labels(tmp_path, monkeypatch):
    root = cf.upstream()
    # Exercise the actual NumPy threshold functions even in the lightweight CI environment.
    name = "rlinf.algorithms.offline.process.advantage"
    spec = importlib.util.spec_from_file_location(
        name, root / "rlinf/algorithms/offline/process/advantage.py"
    )
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    monkeypatch.setitem(sys.modules, name, native)
    catalog = fixture_round(tmp_path)
    args = SimpleNamespace(
        folds=5,
        seed=8,
        steps=1,
        siglip=tmp_path,
        gemma=tmp_path,
        value_override=["actor.model.num_bins=51"],
        score_override=[],
        nproc=1,
    )
    calls = Counter()

    def fake_launch(stage, root, directory, content, nproc=1):
        cfg = yaml.safe_load(content)
        fold = int(directory.name.split("_")[-1])
        calls[fold, stage] += 1
        seen = set()
        for entry in cfg["data"]["train_data_paths"]:
            shard = Path(entry["dataset_path"])
            rows = cf.json_lines(shard / "meta/piper_episodes.jsonl")
            seen.update(r["source_episode_index"] for r in rows)
            assert 3 not in seen
            offset, scores = 0, []
            for local, row in enumerate(rows):
                source = row["source_episode_index"]
                t = pq.read_table(shard / f"data/{local}.parquet")
                n = t.num_rows
                assert t["index"].to_pylist() == list(range(offset, offset + n))
                assert t["image"].to_pylist() == [bytes([source])] * n
                assert t["task_index"].to_pylist() == [source % 2] * n
                scores.extend(
                    {
                        "episode_index": local,
                        "frame_index": i,
                        "advantage_continuous": float(source % 3),
                        "advantage": False,
                    }
                    for i in range(n)
                )
                offset += n
            if stage == "advantages":
                assert shard.parent.name == f"fold_{fold}"
                pq.write_table(pa.Table.from_pylist(scores[::-1]), shard / "meta/advantages_piper.parquet")
        checkpoint = directory / "value/checkpoints/global_step_1/actor/model_state_dict"
        assert cfg["data"]["return_min"] == -303.0 and cfg["data"]["return_max"] == 0.0
        if stage == "value":
            assert [ds["dataset_path"] for ds in cfg["data"]["eval_data_paths"]] == [
                str(tmp_path / "eval_rollout")
            ]
            checkpoint.mkdir(parents=True)
            (checkpoint / "full_weights.pt").write_text(json.dumps(sorted(seen)))
        else:
            assert cfg["data"]["advantage_lookahead_step"] == 25
            assert cfg["advantage"]["value_checkpoint"] == str(checkpoint)
            assert cfg["advantage"]["model"]["num_bins"] == 51
            fit = set(json.loads((checkpoint / "full_weights.pt").read_text()))
            assert not (fit & seen) and fit | seen == set(range(12)) - {3}
            if fold == 2 and calls[fold, stage] == 1:
                raise RuntimeError("interrupted")
        (directory / f"{stage}.yaml").write_text(content)

    monkeypatch.setattr(cf, "launch", fake_launch)
    with pytest.raises(RuntimeError, match="interrupted"):
        cf.crossfit(args, root, tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        cf.verify_labels(tmp_path, catalog)
    cf.crossfit(args, root, tmp_path)
    assert calls[2, "advantages"] == 2
    assert all(calls[f, "value"] == 1 for f in range(5))
    assert all(calls[f, "advantages"] == 1 for f in (0, 1, 3, 4))
    marker = json.loads((tmp_path / "crossfit/complete.json").read_text())
    originals = cf.episodes(tmp_path, catalog)
    assert marker["frames"] == sum(ep.length for ep in originals)
    threshold = np.percentile([float(ep.source % 3) for ep in originals for _ in range(ep.length)], 70)
    assert marker["threshold"] == threshold
    for entry in catalog["train"]:
        group = entry["directory"]
        df = pq.read_table(tmp_path / group / "meta/advantages_piper_oof.parquet").to_pylist()
        expected = [(ep, i) for ep in originals if ep.group == group for i in range(ep.length)]
        for (ep, i), row in zip(expected, df, strict=True):
            assert (row["episode_index"], row["frame_index"], row["source_index"]) == (
                ep.episode,
                i,
                ep.source_start + i,
            )
            assert row["advantage"] == (ep.kind == "sft" or ep.source % 3 >= threshold)
    assert not (tmp_path / "eval_rollout/meta/advantages_piper_oof.parquet").exists()
    init = tmp_path / "initial"
    (init / ASSET_ID).mkdir(parents=True)
    for d in (tmp_path, init / ASSET_ID):
        (d / "norm_stats.json").write_text("{}")
    cfg = settings(SimpleNamespace(stage="cfg", policy_checkpoint=init, override=[]), root, tmp_path)
    assert cfg.data.advantage_tag == "piper_oof"
    previous = calls.copy()
    cf.crossfit(args, root, tmp_path)
    assert calls == previous
    # Recover a damaged published file and a repeated frame in a cached fold.
    (tmp_path / "train_rollout/meta/advantages_piper_oof.parquet").write_bytes(b"partial")
    with pytest.raises(ValueError, match="changed"):
        cf.verify_labels(tmp_path, catalog)
    part = next((tmp_path / "crossfit/shards/fold_0").glob("*/meta/advantages_piper.parquet"))
    t = pq.read_table(part)
    indices = t["frame_index"].to_pylist()
    indices[0] = indices[1]
    pq.write_table(cf.set_column(t, "frame_index", indices), part)
    cf.crossfit(args, root, tmp_path)
    cf.verify_labels(tmp_path, catalog)
    assert calls == previous + Counter({(0, "advantages"): 1})
    args.seed += 1
    with pytest.raises(ValueError, match="configuration changed"):
        cf.crossfit(args, root, tmp_path)
