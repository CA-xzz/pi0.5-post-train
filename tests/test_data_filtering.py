import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_train.data import compute_training_stats, filter_physical_frames, prepare_data, valid_chunk_starts, split_episodes


BOUNDS = [[-2.6179, 2.6179], [0, 3.14], [-2.967, 0], [-1.745, 1.745],
          [-1.22, 1.22], [-2.09439, 2.09439], [0, 1]]
SETTINGS = {"method": "physical_bounds", "bounds": BOUNDS}


def test_physical_filter_rejects_whole_frame_and_keeps_boundaries():
    lower, upper = np.array(BOUNDS, dtype=np.float32).T
    middle = (lower + upper) / 2
    state = np.tile(middle, (6, 1))
    action = state.copy()
    state[0], action[0] = lower, upper
    state[1, 0] = np.nan
    action[2, 2] = np.inf
    action[3, 6] = 1.1
    state[4, 1] = -0.1
    valid, reasons = filter_physical_frames({"observation.state": state, "action": action}, SETTINGS)
    assert valid.tolist() == [True, False, False, False, False, True]
    assert reasons["action"]["nonfinite_indices"] == [2]
    assert reasons["action"]["out_of_bounds_indices"] == [3]
    assert np.isnan(state[1, 0])  # No in-place clipping or source rewriting.


def test_windows_exclude_invalid_targets_and_do_not_cross_episodes():
    episodes = np.repeat([0, 1], 6)
    valid = np.ones(12, dtype=bool)
    valid[[3, 6, 11]] = False
    actual = valid_chunk_starts(episodes, valid, 3)
    assert np.flatnonzero(actual).tolist() == [0, 4, 5, 7, 8]


def test_global_quantiles_use_all_selected_frames_without_episode_averaging():
    # Equal-size episodes around 0 and 10: averaging per-episode quantiles is wrong.
    low = np.linspace(0, 1, 100)
    high = np.linspace(10, 11, 100)
    values = np.tile(np.r_[low, high, 1e6][:, None], (1, 7))
    mask = np.r_[np.ones(200, dtype=bool), False]
    result = compute_training_stats({"action": values}, mask)["action"]
    expected = np.quantile(values[:200], [.01, .99], axis=0)
    np.testing.assert_array_equal(result["q01"], expected[0])
    np.testing.assert_array_equal(result["q99"], expected[1])
    assert result["q01"][0] < .1 and result["q99"][0] > 10.9
    assert result["count"] == [200]


@pytest.mark.parametrize("bounds", [BOUNDS[:6], [[1, 0]] * 7, [[0, float('inf')]] * 7])
def test_invalid_filter_configuration_fails(bounds):
    with pytest.raises(ValueError, match="physical bounds"):
        filter_physical_frames({"action": np.zeros((2, 7))}, {"method": "physical_bounds", "bounds": bounds})


@pytest.mark.parametrize("episode_count", [7, 40, 61])
def test_prepare_data_filters_sampling_and_statistics_without_validation_leakage(tmp_path, episode_count):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": episode_count, "total_frames": episode_count * 10,
        "fps": 10, "features": {"observation.images.image": {"dtype": "video"}}}))
    (root / "meta/piper.json").write_text(json.dumps({"action_representation": "joint_absolute",
        "use_relative_actions": False}))
    rows = []
    base = np.array([0, 1, -1, 0, 0, 0, .5])
    for ep in range(episode_count):
        for frame in range(10):
            value = (base + .01 * frame).tolist()
            rows.append({"index": ep * 10 + frame, "episode_index": ep, "frame_index": frame,
                "timestamp": frame / 10, "observation.state": value, "action": value.copy()})
    # Episode 0 is training; episode 1 is held out with seed 1000.
    rows[4]["action"][0] = float("nan")
    rows[15]["observation.state"] = [1, 2, -2, 1, 1, 1, .9]
    pq.write_table(pa.Table.from_pylist(rows), root / "data/test.parquet")
    cfg = {"seed": 1000, "dataset": {"root": str(root), "fps": 10, "image_keys": ["observation.images.image"],
        "split": "holdout", "outlier_filter": SETTINGS}, "model": {"chunk_size": 3},
        "train": {"validation_frames_per_episode": 10}}
    manifest, train, val = prepare_data(cfg)
    assert 1 in manifest["validation_episodes"]
    assert not set([2, 3, 4]) & set(train)
    assert 0 in train and 5 in train and 9 in train
    assert manifest["outlier_filter"]["rejected_frame_indices"] == [4]
    assert manifest["stats"]["action"]["count"] == [10 * len(manifest["train_episodes"]) - 1]
    mask = [r["episode_index"] in manifest["train_episodes"] and r["index"] != 4 for r in rows]
    for key in ("observation.state", "action"):
        expected = np.quantile(np.array([r[key] for r in rows], dtype=np.float32)[mask], [.01, .99], axis=0)
        np.testing.assert_array_equal(manifest["stats"][key]["q01"], expected[0])
        np.testing.assert_array_equal(manifest["stats"][key]["q99"], expected[1])
    assert len(val) == 10 * len(manifest["validation_episodes"])
    assert np.isnan(pq.read_table(root / "data/test.parquet")["action"].to_pylist()[4][0])


def test_no_valid_windows_or_degenerate_stats_fail():
    assert not valid_chunk_starts(np.zeros(4), np.zeros(4, dtype=bool), 3).any()
    with pytest.raises(ValueError, match="Degenerate"):
        compute_training_stats({"action": np.zeros((4, 7))}, np.ones(4, dtype=bool))


@pytest.mark.parametrize("count,fraction", [(2, .2), (7, .3), (40, .2), (61, .25)])
def test_configurable_holdout_covers_all_episodes(count, fraction):
    settings = {"split": "holdout", "validation_fraction": fraction}
    train, val = split_episodes(count, settings, 1000)
    assert len(val) == max(1, min(count - 1, round(count * fraction)))
    assert not set(train) & set(val)
    assert sorted(train + val) == list(range(count))
    assert (train, val) == split_episodes(count, settings, 1000)


def test_single_episode_supports_all_split_and_rejects_holdout():
    assert split_episodes(1, {"split": "all"}, 1000) == ([0], [])
    with pytest.raises(ValueError, match="at least two"):
        split_episodes(1, {"split": "holdout"}, 1000)
