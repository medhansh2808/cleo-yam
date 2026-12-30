"""RGB recordings for simulation and passive KARMA camera previews."""

import json
import time
from contextlib import ExitStack, contextmanager

import cv2
import numpy as np
import torch
from openpi_control import cameras
from openpi_control.inference import encode_frame

from yam_r2s.legacy.skill_views import anchors, top_crop

ROLES = ("top", "left_wrist", "right_wrist")
SIM_FPS = 20
PREVIEW_FPS = 30
# Reference server logs one image set per six 30 Hz actions.
LOG_STRIDE = 6


@contextmanager
def videos(folder, fps=SIM_FPS):
    folder.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        log = stack.enter_context((folder / "frames.jsonl").open("x"))
        writers = []
        for role in ROLES:
            path = folder / f"{role}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f"Cannot open {path}")
            writers.append(writer)

        def append(frames, **metadata):
            for writer, rgb in zip(writers, frames, strict=True):
                if rgb is None or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Expected 640x480 RGB8 from all three cameras")
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            print(json.dumps(metadata, allow_nan=False), file=log, flush=True)

        yield append


@torch.inference_mode()
def preview(student, serials, folder, seconds):
    """Sample KARMA's RGB readers once per tick. Never start an arm session."""
    if len(set(serials)) != 3:
        raise ValueError("Expected three distinct SDK serials")
    by_sdk = {sdk: asic for asic, sdk in cameras.sdk_present_asic_serials().items()}
    missing = set(serials) - by_sdk.keys()
    if missing:
        raise ValueError(f"RealSense SDK serials unavailable: {sorted(missing)}")
    specs = [
        cameras.CameraSpec(
            role,
            role,
            by_sdk[serial],
            "",
            width=640,
            height=480,
            fps=PREVIEW_FPS,
            pixel_format="rgb8",
        )
        for role, serial in zip(ROLES, serials, strict=True)
    ]
    readers = cameras.open_readers(specs)
    try:
        for reader in readers.values():
            if reader.wait_for_frame() is None:
                raise TimeoutError(f"Missing camera frame from {reader.spec.name}")
        with videos(folder, PREVIEW_FPS) as append:
            snapshots = folder / "jpeg"
            snapshots.mkdir()
            unique = [0] * 3
            start = time.monotonic()
            previous = [None] * 3
            changed = [start] * 3
            for i in range(seconds * PREVIEW_FPS):
                time.sleep(max(0, start + i / PREVIEW_FPS - time.monotonic()))
                frames = [readers[role].latest() for role in ROLES]
                now = time.monotonic()
                for j, frame in enumerate(frames):
                    if frame is not previous[j]:
                        changed[j] = now
                        unique[j] += 1
                    if now - changed[j] > 0.5:
                        raise TimeoutError(f"Stale camera {ROLES[j]}")
                previous = frames
                crop = top_crop(frames[0], student.windows[0])
                offset = student.policy.localize(
                    torch.from_numpy(crop).permute(2, 0, 1)[None], torch.tensor([0])
                )
                xy = anchors(student.layout)[0] + offset[0].numpy()
                snapshot = None
                if i % LOG_STRIDE == 0:
                    snapshot = i // LOG_STRIDE
                    keys = ("top_cam", "left_cam", "right_cam")
                    for key, frame in zip(keys, frames, strict=True):
                        jpeg = encode_frame(frame, jpeg_quality=95)
                        (snapshots / f"{snapshot:04d}_{key}.jpg").write_bytes(jpeg.tobytes())
                append(
                    frames,
                    snapshot=snapshot,
                    frame=i,
                    elapsed_s=now - start,
                    raw_maroon_xy_m=xy.tolist(),
                    reader_counts=[readers[r].frames_read for r in ROLES],
                )
        return dict(
            mode="passive RGB preview",
            fps=PREVIEW_FPS,
            frames=seconds * PREVIEW_FPS,
            nominal_jpeg_hz=PREVIEW_FPS / LOG_STRIDE,
            distinct_reader_frames=dict(zip(ROLES, unique, strict=True)),
            serials=dict(zip(ROLES, serials, strict=True)),
            elapsed_s=time.monotonic() - start,
        )
    finally:
        cameras.close_readers(readers)
