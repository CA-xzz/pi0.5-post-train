"""Train independent RLinf critics on episode folds and publish out-of-fold advantages."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .data import sha256
from .rlinf_recap import DEFAULT_ADVANTAGE_LOOKAHEAD, launch, run_lock, settings, upstream


@dataclass(frozen=True)
class Episode:
    group: str
    kind: str
    episode: int
    source: int
    start: int  # Frame offset in the original exported group.
    length: int
    success: bool
    intervened: bool
    source_start: int = 0  # Frame offset in the original Piper recording dataset.


def json_lines(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def write_json(file, obj):
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def episodes(run, catalog):
    records = {}
    for split in ("train", "eval"):
        for group in catalog[split]:
            meta = run / group["directory"] / "meta"
            rows = json_lines(meta / "episodes.jsonl")
            provenance = json_lines(meta / "piper_episodes.jsonl")
            start = 0
            for i, (row, original) in enumerate(zip(rows, provenance, strict=True)):
                source, length = original["source_episode_index"], row["length"]
                if (
                    row["episode_index"] != i
                    or original["episode_index"] != i
                    or source in records
                    or length <= 0
                    or type(original["success"]) is not bool
                ):
                    raise ValueError(f"Invalid Piper episode mapping at {meta}, episode {i}")
                records[source] = (
                    split,
                    Episode(
                        group=group["directory"],
                        kind=group["type"],
                        episode=i,
                        source=source,
                        start=start,
                        length=length,
                        success=original["success"],
                        intervened=bool(original["interventions"]),
                    ),
                )
                start += length
    result = []
    source_start = 0
    for expected, source in enumerate(sorted(records)):
        if expected != source:
            raise ValueError("Missing original Piper episode in round catalog")
        split, episode = records[source]
        if split == "train":
            result.append(replace(episode, source_start=source_start))
        source_start += episode.length
    return result


def split_folds(rows, count, seed):
    if not 2 <= count <= len(rows):
        raise ValueError(f"--folds must be between 2 and the training episode count ({len(rows)})")
    strata = defaultdict(list)
    for row in rows:
        strata[row.kind, row.success, row.intervened].append(row)
    rng = random.Random(seed)
    folds = [[] for _ in range(count)]
    cursor = 0
    for key in sorted(strata):
        samples = sorted(strata[key], key=lambda ep: ep.source)
        rng.shuffle(samples)
        for episode in samples:
            folds[cursor].append(episode)
            cursor = (cursor + 1) % count
    return [sorted(fold, key=lambda ep: ep.source) for fold in folds]


def set_column(table, name, values):
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"Missing column {name}")
    return table.set_column(
        index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type)
    )


def check_frames(table, ep, start, count):
    if not np.all(table["episode_index"].to_numpy() == ep) or not np.array_equal(
        table["frame_index"].to_numpy(), np.arange(start, start + count)
    ):
        raise ValueError(f"Missing, duplicated or misplaced frames for episode {ep}")


def shard_name(fold, group):
    return f"fold_{fold}/{group}"


def write_shards(run, destination, folds):
    """Store each trajectory once, with dense v2.1 episode and frame offsets per shard."""
    by_group = defaultdict(lambda: defaultdict(list))
    for f, fold in enumerate(folds):
        for ep in fold:
            by_group[ep.group][f].append(ep)
    for group, parts in by_group.items():
        src = run / group
        meta = src / "meta"
        info = json.loads((meta / "info.json").read_text())
        returns = pq.read_table(meta / "returns_piper.parquet").sort_by(
            [("episode_index", "ascending"), ("frame_index", "ascending")]
        )
        if len(returns) != info["total_frames"]:
            raise ValueError(f"Incomplete returns for {group}")
        files = ("episodes.jsonl", "episodes_stats.jsonl", "piper_episodes.jsonl")
        metadata = {name: json_lines(meta / name) for name in files}
        for f, members in parts.items():
            ds = destination / shard_name(f, group)
            out = ds / "meta"
            out.mkdir(parents=True)
            shutil.copyfile(meta / "tasks.jsonl", out / "tasks.jsonl")
            for name, records in metadata.items():
                with (out / name).open("w") as fp:
                    for local, ep in enumerate(members):
                        record = records[ep.episode]
                        if record["episode_index"] != ep.episode:
                            raise ValueError(f"Invalid {name} at episode {ep.episode}")
                        fp.write(json.dumps(dict(record, episode_index=local), ensure_ascii=False) + "\n")
            offset, sidecars = 0, []
            chunks = info["chunks_size"]
            for local, ep in enumerate(members):
                filename = info["data_path"]
                source = src / filename.format(episode_chunk=ep.episode // chunks, episode_index=ep.episode)
                target = ds / filename.format(episode_chunk=local // chunks, episode_index=local)
                target.parent.mkdir(parents=True, exist_ok=True)
                parquet = pq.ParquetFile(source)
                if parquet.metadata.num_rows != ep.length:
                    raise ValueError(f"Wrong episode length at {source}")
                frame = 0
                with pq.ParquetWriter(target, parquet.schema_arrow) as writer:
                    for batch in parquet.iter_batches(batch_size=32):
                        table = pa.Table.from_batches([batch])
                        check_frames(table, ep.episode, frame, len(table))
                        table = set_column(table, "episode_index", np.full(len(table), local))
                        table = set_column(
                            table, "index", np.arange(offset + frame, offset + frame + len(table))
                        )
                        writer.write_table(table)
                        frame += len(table)
                subset = returns.slice(ep.start, ep.length)
                check_frames(subset, ep.episode, 0, ep.length)
                sidecars.append(set_column(subset, "episode_index", np.full(ep.length, local)))
                offset += ep.length
            pq.write_table(pa.concat_tables(sidecars), out / "returns_piper.parquet")
            write_json(
                out / "info.json",
                dict(
                    info,
                    total_episodes=len(members),
                    total_frames=offset,
                    total_chunks=math.ceil(len(members) / chunks),
                    splits={"train": f"0:{len(members)}"},
                ),
            )


def return_bounds(gamma, failure, horizon):
    """A common scale based on the reward rule and episode lengths, independent of outcomes."""
    if not 0 <= gamma <= 1 or not math.isfinite(failure):
        raise ValueError("Expected discount in [0,1] and a finite terminal reward")
    lo, hi = min(0.0, failure), max(0.0, failure)
    last_lo, last_hi = lo, hi
    for _ in range(horizon - 1):
        last_lo, last_hi = -1 + gamma * last_lo, -1 + gamma * last_hi
    # The discounted return is monotone in duration for each fixed terminal reward.
    bounds = min(lo, last_lo), max(hi, last_hi)
    return (-1.0, 0.0) if bounds[0] == bounds[1] else bounds


def fold_paths(folder, folds, held):
    fit, score = [], []
    for f, fold in enumerate(folds):
        for group, kind in sorted({(ep.group, ep.kind) for ep in fold}):
            entry = {"directory": str(folder / "shards" / shard_name(f, group)), "type": kind}
            (score if f == held else fit).append(entry)
    return fit, score


def run_stage(stage, root, directory, cfg, *, cached, nproc=1):
    from omegaconf import OmegaConf

    content = OmegaConf.to_yaml(cfg, resolve=True)
    completed = directory / f"{stage}.yaml"
    if completed.is_file():
        if completed.read_text() != content:
            raise ValueError(f"Completed {directory.name}/{stage} has a different configuration")
        if cached:
            return
        completed.unlink()
    launch(stage, root, directory, content, nproc)


def train_and_score(args, root, run, folds, bounds, evaluation):
    from omegaconf import OmegaConf

    folder = run / "crossfit"
    for f in range(len(folds)):
        directory = folder / f"critic_{f}"
        directory.mkdir(exist_ok=True)
        fit, score = fold_paths(folder, folds, f)
        write_json(directory / "round.json", {"train": fit, "score": score, "eval": evaluation})
        shutil.copyfile(run / "returns.yaml", directory / "returns.yaml")
        options = SimpleNamespace(
            stage="value", override=args.value_override, siglip=args.siglip, gemma=args.gemma
        )
        cfg = settings(options, root, directory)
        if cfg.runner.get("resume_dir") or cfg.actor.model.get("model_path"):
            raise ValueError("Each fold must start independently from the supplied pretrained backbones")
        cfg.runner.max_steps = cfg.runner.save_interval = args.steps
        if not cfg.data.normalize_to_minus_one_zero:
            raise ValueError("RLinf RECAP scoring expects value targets normalized to [-1,0]")
        for key, limit in zip(("return_min", "return_max"), bounds):
            OmegaConf.update(cfg.data, key, limit, force_add=True)
        checkpoint = directory / f"value/checkpoints/global_step_{args.steps}/actor/model_state_dict"
        has_weights = (checkpoint / "full_weights.pt").is_file()
        if not has_weights or not (directory / "value.yaml").is_file():
            (directory / "advantages.yaml").unlink(missing_ok=True)
        run_stage("value", root, directory, cfg, cached=has_weights)
        options.stage, options.override = "advantages", args.score_override
        options.value_checkpoint = checkpoint
        score_cfg = settings(options, root, directory)
        if score_cfg.advantage.get("max_samples") is not None:
            raise ValueError("Cross-fitting requires scoring every frame")
        cached = (directory / "advantages.yaml").is_file()
        if cached:
            try:
                for dataset in score:
                    ds = Path(dataset["directory"])
                    read_scores(ds, [ep for ep in folds[f] if ep.group == ds.name])
            except (ValueError, OSError, KeyError):
                cached = False
        run_stage("advantages", root, directory, score_cfg, cached=cached, nproc=args.nproc)
    return float(score_cfg.advantage.positive_quantile)


def read_scores(ds, members):
    scores = pq.read_table(ds / "meta/advantages_piper.parquet").sort_by(
        [("episode_index", "ascending"), ("frame_index", "ascending")]
    )
    if (
        len(scores) != sum(ep.length for ep in members)
        or not np.isfinite(scores["advantage_continuous"].to_numpy()).all()
    ):
        raise ValueError(f"Incomplete or non-finite out-of-fold scores at {ds}")
    start = 0
    slices = []
    for local, ep in enumerate(members):
        table = scores.slice(start, ep.length)
        check_frames(table, local, 0, ep.length)
        slices.append(table)
        start += ep.length
    return slices


def publish(run, folds, positive_fraction):
    from rlinf.algorithms.offline.process.advantage import (
        apply_boolean_label,
        quantile_threshold,
    )

    if not 0 < positive_fraction < 1:
        raise ValueError("Expected positive quantile in (0,1)")
    folder = run / "crossfit"
    results = defaultdict(list)
    types = {}
    for f, fold in enumerate(folds):
        for group in sorted({ep.group for ep in fold}):
            members = [ep for ep in fold if ep.group == group]
            types[group] = members[0].kind
            ds = folder / "shards" / shard_name(f, group)
            for ep, table in zip(members, read_scores(ds, members), strict=True):
                table = set_column(table, "episode_index", np.full(ep.length, ep.episode))
                table = table.append_column("fold", pa.array(np.full(ep.length, f, dtype=np.int32)))
                table = table.append_column("source_episode_index", pa.array(np.full(ep.length, ep.source)))
                table = table.append_column(
                    "source_index", pa.array(np.arange(ep.source_start, ep.source_start + ep.length))
                )
                results[group].append(table)

    tables = {
        group: pa.concat_tables(parts).sort_by([("source_index", "ascending")])
        for group, parts in results.items()
    }
    values = np.concatenate([table["advantage_continuous"].to_numpy() for table in tables.values()])
    threshold = quantile_threshold(values, positive_fraction)
    manifest = {
        "threshold": threshold,
        "positive_fraction": positive_fraction,
        "frames": len(values),
        "sha256": {},
    }
    with TemporaryDirectory(dir=folder) as temp:
        for group, table in tables.items():
            mask = (
                np.ones(len(table), dtype=bool)
                if types[group] == "sft"
                else apply_boolean_label(table["advantage_continuous"].to_numpy(), threshold, inclusive=True)
            )
            table = set_column(table, "advantage", mask)
            output = Path(temp) / group
            pq.write_table(table, output)
            manifest["sha256"][group] = sha256(output)
        for group in tables:
            (Path(temp) / group).replace(run / group / "meta/advantages_piper_oof.parquet")
        completion = Path(temp) / "complete.json"
        write_json(completion, manifest)
        completion.replace(folder / "complete.json")


def verify_labels(run, catalog):
    complete = run / "crossfit/complete.json"
    if not complete.is_file():
        raise ValueError("Cross-fitting is incomplete; finish crossfit_recap before CFG training")
    hashes = json.loads(complete.read_text())["sha256"]
    if set(hashes) != {entry["directory"] for entry in catalog["train"]}:
        raise ValueError("Cross-fit labels do not cover all training groups")
    for group, digest in hashes.items():
        if sha256(run / group / "meta/advantages_piper_oof.parquet") != digest:
            raise ValueError(f"Cross-fit labels changed for {group}")


def crossfit(args, root, run):
    catalog = json.loads((run / "round.json").read_text())
    rows = episodes(run, catalog)
    folds = split_folds(rows, args.folds, args.seed)
    if args.steps <= 0 or args.nproc <= 0:
        raise ValueError("Training steps and scoring process count must be positive")
    returns = yaml.safe_load((run / "returns.yaml").read_text())["data"]
    bounds = return_bounds(returns["gamma"], returns["failure_reward"], max(ep.length for ep in rows))
    folder = run / "crossfit"
    plan = {
        "source": catalog["source_sha256"],
        "returns": sha256(run / "returns.yaml"),
        "return_bounds": list(bounds),
        "siglip": str(Path(args.siglip).resolve(strict=True)),
        "gemma": str(Path(args.gemma).resolve(strict=True)),
        "seed": args.seed,
        "steps": args.steps,
        "value_override": args.value_override,
        "default_advantage_lookahead_step": DEFAULT_ADVANTAGE_LOOKAHEAD,
        "score_override": args.score_override,
        "folds": [[asdict(ep) for ep in fold] for fold in folds],
    }
    if folder.exists():
        if json.loads((folder / "plan.json").read_text()) != plan:
            raise ValueError("Fold assignment or training configuration changed; use a new round directory")
        if (folder / "complete.json").is_file():
            try:
                verify_labels(run, catalog)
                return
            except (ValueError, OSError):
                (folder / "complete.json").unlink()
    else:
        with TemporaryDirectory(dir=run) as temp:
            staged = Path(temp) / "crossfit"
            write_shards(run, staged / "shards", folds)
            write_json(staged / "plan.json", plan)
            staged.rename(folder)
    evaluation = [dict(entry, directory=str(run / entry["directory"])) for entry in catalog["eval"]]
    fraction = train_and_score(args, root, run, folds, bounds, evaluation)
    publish(run, folds, fraction)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--siglip", required=True)
    p.add_argument("--gemma", required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=3000, help="Independent value-training steps per fold")
    p.add_argument("--nproc", type=int, default=1, help="Processes per held-out scoring job")
    p.add_argument(
        "--value-override", action="append", default=[], help="Repeatable RLinf value Hydra override"
    )
    p.add_argument(
        "--score-override", action="append", default=[], help="Repeatable RLinf advantage Hydra override"
    )
    args = p.parse_args()
    root, run = upstream(), args.run_dir.resolve()
    sys.path.insert(0, str(root))
    with run_lock(run):
        crossfit(args, root, run)


if __name__ == "__main__":
    main()
