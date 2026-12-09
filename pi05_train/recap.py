"""Read Piper episode outcomes and load prompts used by historical policy checkpoints."""
import hashlib
import json

from .data import path


def read_outcomes(source, manifest):
    """Return outcomes and half-open correction intervals keyed by episode ID."""
    lengths = {int(ep): n for ep, n in manifest["episode_lengths"].items()}
    if "approved_demo_sha256" in source:
        if source["approved_demo_sha256"] != manifest["dataset_sha256"]:
            raise ValueError("Approved demonstration digest differs; provide episode outcomes for the new data")
        return {ep: (True, []) for ep in lengths}, source["approved_demo_sha256"]

    if source == {"dataset": True}:
        records = manifest["recap_episodes"]
        raw = json.dumps(records, sort_keys=True).encode()
    else:
        raw = path(source["file"]).read_bytes()
        document = json.loads(raw)
        if document["dataset_sha256"] != manifest["dataset_sha256"]:
            raise ValueError("Outcome annotations refer to another dataset")
        records = document["episodes"]
    outcomes = {}
    for row in records:
        ep, success = row["episode_index"], row["success"]
        if type(ep) is not int or ep not in lengths or ep in outcomes or type(success) is not bool:
            raise ValueError(f"Invalid or duplicate outcome for episode {ep}")
        intervals = row.get("interventions", [])
        for start, stop in intervals:
            if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= lengths[ep]:
                raise ValueError(f"Invalid intervention frame interval in episode {ep}")
        outcomes[ep] = success, intervals
    if outcomes.keys() != lengths.keys():
        raise ValueError("Provide one success/failure annotation for every episode")
    return outcomes, hashlib.sha256(raw).hexdigest()


class ConditionedProcessor:
    """Recover the positive prompt for a historical LeRobot RECAP checkpoint."""
    def __init__(self, pre):
        self.pre = pre

    def __call__(self, batch):
        tasks = batch["task"]
        def positive(task):
            return f"{task.rstrip()} Advantage: positive"
        prompt = positive(tasks) if isinstance(tasks, str) else [positive(task) for task in tasks]
        return self.pre({**batch, "task": prompt})
