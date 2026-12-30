"""Metric RGB-D fusion and support-constrained upright box reconstruction."""

import cv2
import numpy as np
from r2s2r.real2sim.calibration.extrinsics import make_pose


def cloud(frame, T, exclude):
    v, u = np.nonzero((frame.depth > 0.05) & (frame.depth < 3) & ~exclude)
    rays = np.column_stack([u, v, np.ones(len(v))]) @ np.linalg.inv(frame.K).T
    points = rays * frame.depth[v, u, None]
    return points @ T[:3, :3].T + T[:3, 3], frame.rgb[v, u]


def plane(points, threshold=0.005):
    """RANSAC near the ChArUco plane, then least-squares height refinement."""
    rng = np.random.default_rng(2)
    subset = points[np.abs(points[:, 2]) < 0.04]
    if len(subset) < 300:
        raise ValueError("Insufficient tabletop depth near board plane")
    p = subset[rng.choice(len(subset), min(6000, len(subset)), replace=False)]
    best = 0
    for _ in range(100):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if abs(n[2]) < 1e-8 or abs(n[2]) < 0.99 * np.linalg.norm(n):
            continue
        n /= np.linalg.norm(n) * np.sign(n[2])
        score = np.count_nonzero(np.abs((p - a) @ n) < threshold)
        if score > best:
            best, normal, anchor = score, n, a
    if best < max(0.25 * len(p), 200):
        raise ValueError("No dominant horizontal plane")
    inliers = np.abs((subset - anchor) @ normal) < threshold
    center = subset[inliers].mean(axis=0)
    _, s, v = np.linalg.svd(subset[inliers] - center, full_matrices=False)
    if s[1] / np.sqrt(inliers.sum()) < 0.045:
        raise ValueError("Table support too narrow")
    z = v[-1] * np.sign(v[-1, 2])
    y = np.cross(z, [1, 0, 0])
    y /= np.linalg.norm(y)
    return make_pose(np.column_stack([np.cross(y, z), y, z]), center)


def reconstruct(points, colors):
    support = plane(points)
    local = (points - support[:3, 3]) @ support[:3, :3]
    on = np.abs(local[:, 2]) < 0.005
    lo, hi = np.percentile(local[on, :2], [0.5, 99.5], axis=0)
    thickness = 0.04
    table = dict(
        T=support @ make_pose(np.eye(3), [*((lo + hi) / 2), -thickness / 2]),
        size=[*(hi - lo), thickness],
        rgb=np.median(colors[on], axis=0) / 255,
        inliers=int(on.sum()),
        rms_m=np.sqrt(np.mean(local[on, 2] ** 2)),
    )
    inside = ((local[:, :2] > lo) & (local[:, :2] < hi)).all(axis=1)
    keep = inside & (local[:, 2] > 0.012) & (local[:, 2] < 0.35)
    p, c = local[keep], colors[keep]
    if not len(p):
        return table, []
    # Cluster in metric XY to avoid camera-dependent pixel thresholds.
    cell = 0.004
    uv = ((p[:, :2] - lo) / cell).astype(int)
    grid = np.zeros(tuple(uv.max(axis=0)[::-1] + 1), np.uint16)
    np.add.at(grid, (uv[:, 1], uv[:, 0]), 1)
    occupied = cv2.dilate((grid > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, labels = cv2.connectedComponents(occupied)
    ids = labels[uv[:, 1], uv[:, 0]]
    boxes = []
    counts = np.bincount(ids, minlength=n)
    for label in np.flatnonzero(counts >= 50):
        cluster = p[ids == label]
        height = np.percentile(cluster[:, 2], 97)
        top = cluster[cluster[:, 2] > height - 0.007, :2]
        if len(top) < 25:
            continue
        _, _, angle = cv2.minAreaRect(top.astype(np.float32))
        a = np.deg2rad(angle)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        lower, upper = np.percentile(top @ rot[:2, :2], [0.5, 99.5], axis=0)
        size = upper - lower
        if min(size) < 0.012:
            continue
        center = rot @ np.array([*((lower + upper) / 2), height / 2])
        boxes.append(
            dict(
                T=support @ make_pose(rot, center),
                size=[*size, height],
                rgb=np.median(c[ids == label], axis=0) / 255,
                points=int(counts[label]),
            )
        )
    return table, boxes
