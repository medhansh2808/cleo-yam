"""Versioned static stops. Depth is optical Z in metres on the rectified RGB grid."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpi_control.rigs import resolve_rig

RIG = resolve_rig("yam_bimanual")
ROLES = RIG.camera_names
SIDES = ("left", "right")


def write_json(path: Path, value):
    def convert(x):
        return x.tolist() if isinstance(x, np.ndarray) else x.item()

    path.write_text(json.dumps(value, default=convert, allow_nan=False, indent=2) + "\n")


def state_array(q):
    a = np.asarray(q, float)
    if a.shape != (2, 7) or not np.isfinite(a).all() or np.any((a[:, 6] < 0) | (a[:, 6] > 1)):
        raise ValueError("Expected two rows of six radians and native opening fraction [0,1]")
    return a


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    serial: str
    host_ns: int
    metadata: dict

    def __post_init__(self):
        h, w = self.depth.shape
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("RGB must be uint8 aligned with depth")
        if (
            self.depth.dtype.kind != "f"
            or not np.isfinite(self.depth).all()
            or self.depth.min() < 0
        ):
            raise ValueError("Expected finite depth metres, zero for holes")
        k = self.K
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or k[0, 1]
            or k[1, 0]
            or not self.serial
        ):
            raise ValueError("Invalid rectified camera")

    def profile(self):
        return dict(K=self.K.tolist(), shape=list(self.depth.shape), serial=self.serial)


@dataclass
class Stop:
    kind: str
    source: str
    q: np.ndarray | None
    frames: dict[str, list[Frame]]
    telemetry: dict

    def __post_init__(self):
        if self.q is not None:
            self.q = state_array(self.q)
        if self.kind not in ("fit", "holdout", "scene") or self.source not in (
            "synthetic",
            "recorded",
        ):
            raise ValueError("Unknown stop kind or source")
        if set(self.frames) != set(ROLES) or any(not v for v in self.frames.values()):
            raise ValueError("Need every YAM camera role")
        if len({v[0].serial for v in self.frames.values()}) != len(ROLES):
            raise ValueError("Duplicated camera")
        for batch in self.frames.values():
            if any(f.profile() != batch[0].profile() for f in batch):
                raise ValueError("Camera profile changed during stop")

    @property
    def profiles(self):
        return {r: self.frames[r][0].profile() for r in ROLES}

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=False)
        meta = dict(
            spec="yam.stop/v1",
            kind=self.kind,
            source=self.source,
            q=self.q,
            telemetry=self.telemetry,
            profiles=self.profiles,
            frames={},
        )
        for role, batch in self.frames.items():
            meta["frames"][role] = []
            for i, f in enumerate(batch):
                np.savez_compressed(folder / f"{role}-{i}.npz", rgb=f.rgb, depth=f.depth)
                meta["frames"][role].append(dict(host_ns=f.host_ns, metadata=f.metadata))
        write_json(folder / "stop.json", meta)

    @classmethod
    def load(cls, folder: Path, *, require_state=True):
        m = json.loads((folder / "stop.json").read_text())
        if m["spec"] != "yam.stop/v1":
            raise ValueError("Unsupported recording")
        if require_state and m["q"] is None:
            raise ValueError(f"{folder} requires measured joints. Use bind with matching telemetry")
        frames = {}
        for role in ROLES:
            p = m["profiles"][role]
            frames[role] = []
            for i, row in enumerate(m["frames"][role]):
                with np.load(folder / f"{role}-{i}.npz", allow_pickle=False) as data:
                    f = Frame(data["rgb"], data["depth"], np.asarray(p["K"]), p["serial"], **row)
                if f.profile() != p:
                    raise ValueError("Unexpected stream dimensions")
                frames[role].append(f)
        return cls(m["kind"], m["source"], m["q"], frames, m["telemetry"])
