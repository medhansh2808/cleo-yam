"""Offline alignment for the 640x480 December four-bottle capture pair."""

import json

import cv2
import numpy as np

from yam_r2s.reconstruction.recording import SIDES, write_json
from yam_r2s.simulation.station import Chain, body_pose


def read(root, role):
    folder = root / role
    k = json.loads((folder / "intrinsics.json").read_text())
    depth = np.load(folder / "depth_m.npy", allow_pickle=False)
    raw = cv2.imread(str(folder / "depth.png"), -1)
    rgb = cv2.imread(str(folder / "rgb.png"))
    if (
        not k["depth_aligned_to_color"]
        or depth.shape != (480, 640)
        or not np.isfinite(depth).all()
        or not np.allclose(depth, raw * k["depth_scale"])
        or rgb.shape[:2] != depth.shape
    ):
        raise ValueError(f"Invalid aligned RGB-D frame in {folder}")
    return k, depth, rgb


def arm_seed(side):
    # FK fit of a planar rest pose to approximate wrist housing location and pitch.
    chain = Chain()
    q = np.array([1.0, 0.7, 0.1])

    def error(x):
        chain.frames([[0, *x, 0, 0]], (chain.wrist,))
        cam = body_pose(chain.data, "left_camera")
        return np.array([cam[0, 3] - 0.198, cam[2, 3] - 0.238, cam[2, 2] + 0.48])

    for _ in range(20):
        jac = np.column_stack([(error(q + d) - error(q)) / 1e-5 for d in np.eye(3) * 1e-5])
        q -= np.clip(np.linalg.pinv(jac) @ error(q), -0.15, 0.15)
    if np.linalg.norm(error(q)) > 0.001:
        raise ValueError("Cannot initialize wrist estimate")
    return [-0.16 if side == "left" else 0.16, *q, 0, 0, 0.98]


def fit_arm(side, spec):
    """Regularized FK fit to manually selected pixels. Valid for this frame only."""
    chain = Chain()
    left = side == "left"
    camera = side + "_wrist"
    K = spec["profiles"][camera]["K"]
    idx = 0 if left else 1
    base = spec["base_xyz_m"][idx]
    xy = spec["bottle_xy_m"]
    # Visible waist/shoulder points and bases of the two tall bottles plus far rim.
    # Centreline pixels are approximate, particularly at occluded endpoints.
    yaw = spec["bin_yaw_rad"]
    c, s = np.cos(yaw), np.sin(yaw)
    rim = spec["bin_xy_m"] + np.array([[c, -s], [s, c]]) @ [0.1265, 0.09 if left else -0.09]
    if left:
        points = [[*xy[1], 0], [*xy[1], 0.20], [*rim, 0.13], [*xy[0], 0.1]]
        pixels = [[276, 313], [272, 66], [490, 166], [36, 300]]
    else:
        points = [[*xy[2], 0], [*xy[2], 0.26], [*rim, 0.13], [*xy[3], 0.20], [*xy[3], 0]]
        pixels = [[296, 307], [288, 9], [98, 155], [495, 165], [444, 419]]
    prior = np.array(arm_seed(side)[:6])

    def residual(q):
        chain.frames([q], (chain.wrist,))
        cam = body_pose(chain.data, "left_camera")
        uv = (np.asarray(points) - base - cam[:3, 3]) @ cam[:3, :3] @ K.T
        return np.r_[
            ((uv[:, :2] / uv[:, 2:] - pixels) / 12).ravel(),
            (q - prior) / [0.08, 0.08, 0.08, 0.1, 0.24, 0.06],
        ]

    q = prior.copy()
    for _ in range(20):
        r = residual(q)
        jac = np.column_stack([(residual(q + d) - r) / 1e-5 for d in np.eye(6) * 1e-5])
        q = np.clip(q - np.linalg.lstsq(jac, r, rcond=None)[0], *chain.model.jnt_range[:6].T)
    return [*q, 0.98]


def refine_center(seed, mask, parts, pose, K):
    """Search near the depth seed using the projected bottle cross sections."""
    theta = np.arange(32) * np.pi / 16
    rings = []
    start = 0
    for end, a, b, _ in parts:
        rings.append(
            [
                [r * np.cos(t) / 1000, r * np.sin(t) / 1000, z / 1000]
                for r, z in [(a, start), (b, end)]
                for t in theta
            ]
        )
        start = end
    rings = np.asarray(rings)
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    a, b = max(0, x - 40), max(0, y - 40)
    patch = mask[b : y + h + 40, a : x + w + 40]

    def overlap(xy):
        uv = (rings + np.r_[xy, 0] - pose[:3, 3]) @ pose[:3, :3] @ K.T
        uv = np.rint(uv[:, :, :2] / uv[:, :, 2:] - [a, b]).astype(np.int32)
        proj = np.zeros_like(patch, dtype=np.uint8)
        for pts in uv:
            cv2.fillConvexPoly(proj, cv2.convexHull(pts), 1)
        return (proj & patch).sum() / (proj | patch).sum()

    best = seed
    for step in (0.005, 0.001):
        best = max(
            (best + np.array([i, j]) * step for i in range(-4, 5) for j in range(-4, 5)),
            key=overlap,
        )
    return best


def fit(scene, reference, out, shapes):
    profiles = {}
    # Inferred by which side of the box appears in each wrist image.
    for role, folder in [("top", "top"), ("left_wrist", "wrist_2"), ("right_wrist", "wrist_1")]:
        k, d, image = read(scene, folder)
        other, bg, _ = read(reference, folder)
        if any(k[a] != other[a] for a in k if a != "valid_depth_fraction"):
            raise ValueError("Camera configuration changed")
        K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
        profiles[role] = dict(shape=list(d.shape), K=K)
        if role == "top":
            if any(k["coefficients"]):
                raise ValueError("This fit assumes rectified overhead pixels")
            z, empty, rgb = d, bg, image
            v, u = np.indices(z.shape)
            rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
    # Clear area in front of the container. World origin below optical centre.
    patch = (u > 210) & (u < 470) & (v > 270) & (v < 410) & (empty > 0) & (z > 0)
    points = rays[patch] * empty[patch, None]
    for _ in range(3):
        if len(points) < 5000:
            raise ValueError("Insufficient table support")
        center = points.mean(0)
        normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
        points = points[abs((points - center) @ normal) < 0.010]
    if normal[2] > 0:
        normal *= -1
    left = np.cross(normal, [0, -1, 0])
    left /= np.linalg.norm(left)
    T = np.eye(4)
    T[:3, :3] = [np.cross(left, normal), left, normal]
    T[2, 3] = -normal @ center
    rays = rays @ T[:3, :3].T
    xyz = rays * z[:, :, None] + T[:3, 3]
    mask = (empty - z > 0.025) & (z > 0) & (xyz[:, :, 2] > 0.01) & (xyz[:, :, 2] < 0.45)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    ids = sorted([i for i in range(1, len(stats)) if stats[i, 4] > 1500], key=lambda i: stats[i, 0])
    if len(ids) != 4:
        raise ValueError("Expected four separated bottle components for this layout")
    xy = []
    heights = []
    regions = np.zeros_like(labels)
    for j, i in enumerate(ids, 1):
        regions[labels == i] = j
        pts = xyz[labels == i]
        h = np.percentile(pts[:, 2], 98)
        heights.append(h)
        cap = pts[abs(pts[:, 2] - h) < 0.010, :2]
        if len(cap) < 10:
            raise ValueError("Insufficient cap depth")
        xy.append(
            refine_center(
                np.median(cap, axis=0), labels == i, shapes[j - 1], T, profiles["top"]["K"]
            )
        )
    # Hand-annotated outside rim corners in clockwise order from near left.
    rr = rays[[222, 57, 60, 223], [260, 269, 390, 390]]
    rim = rr * ((0.130 - T[2, 3]) / rr[:, 2, None])
    axis = rim[1] + rim[2] - rim[0] - rim[3]
    spec = dict(
        spec="cleo.bottles/v1",
        profiles=profiles,
        top_pose=T,
        bottle_xy_m=xy,
        observed_p98_m=heights,
        bin_xy_m=rim[:, :2].mean(0),
        bin_yaw_rad=np.arctan2(axis[1], axis[0]),
        base_xyz_m=[[-0.031, 0.274, 0.030], [-0.031, -0.309, 0.030]],
    )
    spec["q"] = [fit_arm(s, spec) for s in SIDES]
    write_json(out / "layout.json", spec)
    np.savez_compressed(out / "cloud.npz", xyz_m=xyz[regions > 0], id=regions[regions > 0])
    return spec, (regions, z, rgb)
