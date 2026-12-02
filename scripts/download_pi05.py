#!/usr/bin/env python3
"""Download the pinned official pi05_base checkpoint with resume and SHA256 verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
SIZE = 14467165872
SHA256 = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
CHUNK_SIZE = 64 * 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/pi05_base"))
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    folder = args.model_dir
    folder.mkdir(parents=True, exist_ok=True)
    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    base = f"https://huggingface.co/lerobot/pi05_base/resolve/{REVISION}"
    for name in ["config.json", "policy_preprocessor.json", "policy_postprocessor.json", "README.md"]:
        r = requests.get(base + "/" + name, proxies=proxies, timeout=(15, 60))
        r.raise_for_status()
        (folder / name).write_bytes(r.content)
    tokenizer = folder / "paligemma_tokenizer.model"
    if not tokenizer.exists():
        r = requests.get("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
                         proxies=proxies, timeout=(15, 60))
        r.raise_for_status()
        tokenizer.write_bytes(r.content)
    target = folder / "model.safetensors"
    partial = folder / "model.safetensors.partial"
    progress = folder / "download_progress.json"
    started = time.monotonic()
    count = (SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE
    if not target.exists():
        done = set()
        if partial.exists() and progress.exists():
            state = json.loads(progress.read_text())
            if state["sha256"] != SHA256 or state["chunk_size"] != CHUNK_SIZE:
                raise ValueError("Partial download metadata does not match this checkpoint")
            done = set(state["completed_chunks"])
        fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, SIZE)
        local = threading.local()

        def download_chunk(index):
            if not hasattr(local, "session"):
                local.session = requests.Session()
            start = index * CHUNK_SIZE
            end = min(SIZE, start + CHUNK_SIZE) - 1
            expected_range = f"bytes {start}-{end}/{SIZE}"
            for attempt in range(6):
                try:
                    with local.session.get(
                        base + "/model.safetensors", params={"download": "true", "chunk": index},
                        headers={"Range": f"bytes={start}-{end}"}, proxies=proxies,
                        stream=True, timeout=(15, 60),
                    ) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                            raise ValueError(f"Unexpected range: {response.headers.get('Content-Range')}")
                        offset = start
                        for block in response.iter_content(2 * 1024**2):
                            if offset + len(block) > end + 1:
                                raise ValueError("Range response exceeded requested length")
                            view = memoryview(block)
                            while view:
                                written = os.pwrite(fd, view, offset)
                                if written <= 0:
                                    raise OSError("Short write")
                                offset += written
                                view = view[written:]
                        if offset != end + 1:
                            raise ValueError("Truncated range response")
                    return index
                except Exception as exc:
                    print(json.dumps({"retry_chunk": index, "attempt": attempt + 1,
                                      "error": type(exc).__name__}), flush=True)
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 15))

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(download_chunk, index) for index in range(count) if index not in done]
                for future in as_completed(futures):
                    done.add(future.result())
                    completed_bytes = sum(min(CHUNK_SIZE, SIZE - i * CHUNK_SIZE) for i in done)
                    state = {"sha256": SHA256, "chunk_size": CHUNK_SIZE,
                             "completed_chunks": sorted(done), "completed_bytes": completed_bytes,
                             "total_bytes": SIZE, "updated": time.time()}
                    temp = progress.with_suffix(".tmp")
                    temp.write_text(json.dumps(state) + "\n")
                    temp.replace(progress)
                    if len(done) % 8 == 0 or len(done) == count:
                        print(json.dumps({"completed_gb": completed_bytes / 1e9,
                                          "total_gb": SIZE / 1e9,
                                          "elapsed_s": time.monotonic() - started}), flush=True)
            os.fsync(fd)
        finally:
            os.close(fd)
        partial.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024**2), b""):
            digest.update(block)
    if target.stat().st_size != SIZE or digest.hexdigest() != SHA256:
        raise ValueError("Official checkpoint SHA256 verification failed")
    report = {"repository": "lerobot/pi05_base", "revision": REVISION,
              "sha256": digest.hexdigest(), "bytes": SIZE,
              "download_and_verify_seconds": time.monotonic() - started}
    (folder / "download_verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
