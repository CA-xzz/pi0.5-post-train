"""Piper-to-RLinf observation and action transport (no ML runtime dependency)."""
import io
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np


def observation(state, frames, task):
    return {"state": np.asarray(state, dtype=np.float32).copy(), "task": task,
            "image": frames["image"].rgb.copy(), "wrist_image": frames["image2"].rgb.copy()}


class RLinfClient:
    def __init__(self, url, fps=25):
        self.url = url.rstrip("/")
        with urlopen(self.url + "/info", timeout=10) as resp:
            meta = json.load(resp)
        if (meta["interface"] != "piper-rlinf-v1" or meta["fps"] != fps
                or meta["action_representation"] != "joint_absolute"
                or not 5 <= meta["action_steps"] <= 10):
            raise ValueError("Incompatible Piper policy server")
        self.checkpoint = Path(meta["checkpoint"])
        self.action_steps = meta["action_steps"]
        self.scale = meta["guidance_scale"]
        self.warmed = False

    def predict(self, obs):
        start = time.monotonic()
        payload = io.BytesIO()
        np.savez(payload, **obs)
        req = Request(self.url + "/infer", data=payload.getvalue(),
                      headers={"Content-Type": "application/octet-stream"})
        with urlopen(req, timeout=2 if self.warmed else 120) as resp:
            if resp.headers.get("X-Piper-Policy") != self.checkpoint.name:
                raise RuntimeError("Policy server changed during this session")
            actions = np.load(io.BytesIO(resp.read(8193)), allow_pickle=False)
        if actions.shape != (self.action_steps, 7) or not np.isfinite(actions).all():
            raise ValueError("RLinf returned an invalid absolute action chunk")
        self.warmed = True
        return actions, time.monotonic() - start
