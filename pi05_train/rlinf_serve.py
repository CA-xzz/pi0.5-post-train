"""Serve the trained upstream OpenPI CFG sampler to the Piper collector or preview."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

from .rlinf_checkpoint import ASSET_ID, PRESET, REVISION, verify_weights
from .rlinf_recap import upstream


def env_observation(obs):
    import torch

    main, wrist = obs["image"], obs["wrist_image"]
    state, task = obs["state"], obs["task"].item()
    if (main.dtype != np.uint8 or main.ndim != 3 or main.shape[-1] != 3 or wrist.dtype != np.uint8
            or wrist.shape != main.shape or state.shape != (7,) or not np.isfinite(state).all()
            or not isinstance(task, str) or not task.strip()):
        raise ValueError("Expected two RGB images, seven joint/gripper values and a task")
    return {"main_images": torch.from_numpy(main[None]), "wrist_images": torch.from_numpy(wrist[None]),
            "states": torch.from_numpy(state[None]).float(), "task_descriptions": [task]}


def load_sampler(checkpoint, scale):
    import torch
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi_cfg import get_model
    from .data import sha256

    meta = json.loads((checkpoint / "piper_rlinf.json").read_text())
    if meta["rlinf_revision"] != REVISION or "openpi" not in meta:
        raise ValueError("Expected a trained RLinf CFG policy from the pinned revision")
    if (sha256(checkpoint / "model_state_dict/full_weights.pt") != meta["weights_sha256"]
            or sha256(checkpoint / ASSET_ID / "norm_stats.json") != meta["norm_stats_sha256"]):
        raise ValueError("Exported policy weights or normalization have changed")
    scale = meta["openpi"]["cfgrl_guidance_scale"] if scale is None else scale
    if not math.isfinite(scale):
        raise ValueError("Expected a finite guidance scale")
    config = dict(meta["openpi"], cfgrl_guidance_scale=scale)
    if config["config_name"] != PRESET:
        raise ValueError("Unsupported camera/action transform")
    verify_weights(checkpoint, config)
    model = get_model(OmegaConf.create({"model_path": str(checkpoint), "openpi": config}))
    model = model.eval().to("cuda")

    @torch.inference_mode()
    def predict(obs):
        actions, _ = model.predict_action_batch(env_observation(obs), mode="eval")
        actions = np.asarray(actions[0], dtype=np.float32)
        if actions.shape != (config["action_chunk"], 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid CFG policy output")
        return actions

    identity = hashlib.sha256(json.dumps(dict(meta, openpi=config), sort_keys=True).encode()).hexdigest()
    return predict, dict(interface="piper-rlinf-v1", checkpoint=identity, fps=meta["fps"], action_steps=config["action_chunk"],
                         action_representation="joint_absolute", guidance_scale=scale)


def handler(predict, meta):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Piper-Policy", meta["checkpoint"])
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/info":
                return self.send_error(404)
            self.send_bytes(json.dumps(meta).encode(), "application/json")

        def do_POST(self):
            if self.path != "/infer":
                return self.send_error(404)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError("Invalid observation size")
                body = io.BytesIO(self.rfile.read(size))
                with zipfile.ZipFile(body) as archive:
                    if any(f.compress_type != zipfile.ZIP_STORED for f in archive.infolist()):
                        raise ValueError("Expected an uncompressed observation")
                body.seek(0)
                with np.load(body, allow_pickle=False) as obs:
                    actions = predict(obs)
                output = io.BytesIO()
                np.save(output, actions, allow_pickle=False)
            except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                return self.send_error(400, str(exc))
            self.send_bytes(output.getvalue(), "application/octet-stream")

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--guidance-scale", type=float)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8810)
    args = p.parse_args()
    sys.path.insert(0, str(upstream()))
    predict, meta = load_sampler(args.checkpoint.resolve(), args.guidance_scale)
    with HTTPServer((args.host, args.port), handler(predict, meta)) as server:
        print(json.dumps(meta), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
