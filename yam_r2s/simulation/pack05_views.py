"""Two-target scene and photo-textured RGB observations for Pack05."""

import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from yam_r2s.simulation.adaptive_env import AdaptivePacking
from yam_r2s.simulation.adaptive_views import Views

ATLAS = Path(__file__).resolve().parents[2] / "examples" / "pack05-textures.png"


def station_layout(teacher):
    layout = json.loads((ATLAS.parent / "station05/station.json").read_text())
    if layout["profiles"] != teacher["profiles"] or layout["q"] != teacher["q"]:
        raise ValueError("Teacher uses different start or camera profiles")
    return layout


def make_atlas(empty, occupied):
    # Dec 28 empty and Dec 30 occupied framing. Background crops exclude arms and carton.
    def tile(root, role, y, x, h, w):
        img = cv2.imread(str(root / role / "rgb.png"))
        if img is None or img.shape != (480, 640, 3):
            raise ValueError(role)
        return cv2.resize(img[y : y + h, x : x + w], (64, 64))

    cv2.imwrite(
        str(ATLAS),
        np.hstack(
            [
                tile(empty, "top", 106, 5, 126, 205),
                tile(empty, "top", 0, 0, 94, 208),
                tile(empty, "wrist_2", 0, 0, 241, 450),
                tile(empty, "wrist_1", 0, 158, 240, 460),
                tile(occupied, "wrist_2", 67, 291, 203, 80),
                tile(occupied, "wrist_1", 61, 359, 216, 67),
                tile(empty, "wrist_2", 249, 509, 85, 83),
                tile(empty, "top", 60, 270, 188, 116),
            ]
        ),
    )


class Pair(AdaptivePacking):
    def _jitter(self, seed, jitter):
        if "wrist_mounts" in self.layout:
            self.start[1:3, :2] = sample_xy(self.layout, seed, self.span)
            if self.vary_box:
                self.start[4, :2] += np.random.default_rng([seed, 88]).uniform(-0.025, 0.025, 2)
            return
        rng = np.random.default_rng(seed)
        span = self.span
        self.start[1:3, :2] += rng.uniform(-span, span, (2, 2))
        # Keep the entire bottle footprint inside the far edge of the table.
        for i, r in [(1, 0.040), (2, 0.038)]:
            while self.start[i, 0] + r > 0.561:
                self.start[i, 0] = self.nominal[i, 0] + rng.uniform(-span, span)
        if self.vary_box:
            self.start[4, :2] += rng.uniform(-0.025, 0.025, 2)

    def begin(self, seed, domain, *, textures=False):
        self.span = {"lab_easy": 0.005, "lab": 0.020, "lab_wide": 0.030}[domain]
        # Carton variation is restricted to perception pretraining.
        self.vary_box = getattr(self, "pretraining", False)
        if self.vary_box:
            self.span = 0.050
        super().begin(seed, domain, textures=False)


class PhotoViews(Views):
    def __init__(self, task, augment):
        super().__init__(task, False)
        self.train = augment
        self.tiles = np.split(cv2.cvtColor(cv2.imread(str(ATLAS)), cv2.COLOR_BGR2RGB), 8, axis=1)
        rng = self.rng
        m = task.env.model
        if not hasattr(task, "original"):
            task.original = [
                v.copy()
                for v in (
                    m.cam_pos,
                    m.cam_quat,
                    m.light_dir,
                    m.light_diffuse,
                    m.vis.headlight.ambient,
                )
            ]
        for v, base in zip(
            (m.cam_pos, m.cam_quat, m.light_dir, m.light_diffuse, m.vis.headlight.ambient),
            task.original,
            strict=True,
        ):
            v[:] = base
        if augment:
            m.cam_pos[:] += rng.uniform(-0.0015, 0.0015, m.cam_pos.shape)
            for q in m.cam_quat:
                delta = np.empty(4)
                mj.mju_euler2Quat(delta, rng.uniform(-0.003, 0.003, 3), "xyz")
                mj.mju_mulQuat(q, q.copy(), delta)
            m.light_dir[0] = [*rng.uniform(-0.6, 0.6, 2), -1]
            m.light_diffuse[0] = rng.uniform(0.2, 0.55, 3)
            m.vis.headlight.ambient[:] = rng.uniform(0.3, 0.6)
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = rng.random() < 0.8
        mj.mj_forward(m, task.env.data)
        self.gain = rng.uniform(0.82, 1.18, 3) if augment else np.ones(3)
        self.mix = rng.uniform(0.25, 0.75) if augment else 0.55
        self.labels = np.zeros(m.ngeom + 1, np.uint8)
        self.labels[m.geom("table").id] = 1
        for i, name in enumerate(("maroon", "orange", "carton")):
            self.labels[np.where(m.geom_bodyid == m.body(name).id)[0]] = 2 + i
        self.back = [cv2.resize(t, (320, 240)) for t in self.tiles[:4]]

    def capture(self, task, top_only=False):
        frames = []
        masks = []
        for i, role in enumerate(("top", "left_wrist", "right_wrist")):
            self.renderer.update_scene(task.env.data, role, scene_option=self.options)
            rgb = self.renderer.render().copy()
            self.renderer.enable_segmentation_rendering()
            ids = self.renderer.render()[:, :, 0]
            self.renderer.disable_segmentation_rendering()
            labels = self.labels[ids]
            masks.append(labels)
            rgb[ids < 0] = self.back[i + 1][ids < 0]
            for label in range(1, 5):
                mask = labels == label
                x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
                if not w:
                    continue
                tile = self.back[0] if label == 1 else cv2.resize(self.tiles[label + 2], (w, h))
                if label == 4 and i == 0:
                    tile = cv2.resize(self.tiles[7], (w, h))
                if label == 1:
                    tile = tile[y : y + h, x : x + w]
                patch = rgb[y : y + h, x : x + w]
                area = mask[y : y + h, x : x + w]
                patch[area] = cv2.addWeighted(patch, 1 - self.mix, tile, self.mix, 0)[area]
            if self.train:
                rgb = np.clip(
                    rgb * self.gain + self.rng.normal(0, 3, (240, 320, 1)), 0, 255
                ).astype(np.uint8)
                if self.rng.random() < 0.15:
                    rgb = cv2.GaussianBlur(rgb, (3, 3), 0)
                if self.rng.random() < 0.25:
                    ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        rgb = cv2.imdecode(buf, 1)
            if top_only:
                return rgb
            frames.append(
                rgb if not i else cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
            )
        self.masks = np.array(masks)
        return np.vstack([frames[0], np.hstack(frames[1:])])


def sample_xy(layout, seed, span):
    """Cover the two recorded setups, respecting the modeled tabletop."""
    rng = np.random.default_rng(seed)
    current = np.asarray(layout["bottle_xy_m"])[1:3]
    previous = np.asarray(layout["previous_xy_m"])
    # Independent offsets between the earlier and current locations. Reserve
    # a fraction of episodes for the latest setup, close to the far table edge.
    if rng.random() < 0.35:
        previous = current
    low = np.minimum(current, previous) - span
    high = np.maximum(current, previous) + span
    high[:, 0] = np.minimum(high[:, 0], 0.561 - np.array([0.040, 0.038]))
    if np.any(low >= high):
        raise ValueError("Unreachable bottle sampling bounds")
    return rng.uniform(low, high)


class CaptureObjects:
    """Static detector supervision only. Translate each masked crop by projected XY change."""

    def __init__(self, layout):
        self.layout = layout
        tiles = cv2.imread(str(ATLAS.parent / "station05/objects.png"), cv2.IMREAD_UNCHANGED)
        self.tiles = np.split(tiles[:, :, [2, 1, 0, 3]], 3, axis=1)
        self.source = self.project(np.array([*layout["bottle_xy_m"][1:3], layout["bin_xy_m"]]))

    def project(self, xy):
        T = np.array(self.layout["top_pose"])
        K = np.array(self.layout["profiles"]["top"]["K"])
        p = (np.c_[xy, [0.125, 0.125, 0.065]] - T[:3, 3]) @ T[:3, :3] @ K.T
        return p[:, :2] / p[:, 2:] / 2

    def paste(self, background, task, flags):
        shift = self.project(task.start[[1, 2, 4], :2]) - self.source
        origins = np.array([[48, 0], [248, 0], [144, 8]])
        for tile, offset, visible in zip(self.tiles, shift + origins, flags, strict=True):
            if not visible:
                continue
            layer = cv2.warpAffine(tile, np.column_stack([np.eye(2), offset]), (320, 240))
            alpha = layer[:, :, 3:] / 255.0
            # RGB is premultiplied by the hand mask before downsampling.
            background[:] = np.clip(layer[:, :, :3] + background * (1 - alpha), 0, 255)
        return background
