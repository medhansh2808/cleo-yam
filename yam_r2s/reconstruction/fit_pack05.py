"""Offline marker-free fit for the three December station recordings."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from yam_r2s.reconstruction.bottle_fit import read, refine_center
from yam_r2s.reconstruction.recording import write_json
from yam_r2s.reconstruction.vision import render
from yam_r2s.simulation.bottles import BIN, PROFILES, build_xml
from yam_r2s.simulation.station import Env, body_pose

# Manually annotated outer rim, near-left then clockwise, in the overhead frames.
RIMS = (
    [[260, 222], [269, 57], [390, 60], [390, 223]],
    [[295, 209], [301, 46], [420, 46], [429, 211]],
)
# Wrist landmarks: bottle bottom centre, shoulder centre, far carton rim and foot.
LANDMARKS = (
    (
        [[277, 310], [272, 64], [490, 166], [463, 268]],
        [[296, 302], [290, 52], [99, 155], [134, 260]],
    ),
    (
        [[332, 293], [330, 57], [545, 167], [507, 266]],
        [[380, 295], [397, 49], [154, 156], [188, 260]],
    ),
)
ROLES = ("top", "left_wrist", "right_wrist")
FOLDERS = ("top", "wrist_2", "wrist_1")
SERIALS = ("243622071623", "409122274921", "352122271723")


def project(p, T, K):
    a = (p - T[:3, 3]) @ T[:3, :3] @ K.T
    if np.any(a[:, 2] <= 0):
        raise ValueError("Points behind camera")
    return a[:, :2] / a[:, 2:]


def rotation(yaw):
    return Rotation.from_rotvec([0, 0, yaw]).as_matrix()[:2, :2]


def rim(x):
    return np.column_stack(
        (
            np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * (BIN[:2] / 2) @ rotation(x[2]).T
            + x[:2],
            np.full(4, BIN[2]),
        )
    )


def fit_box(points, T, K, initial):
    def fun(x):
        return (project(rim(x), T, K) - points).ravel()

    result = least_squares(fun, initial, loss="soft_l1", f_scale=3)
    rms = np.sqrt(np.mean(np.sum(fun(result.x).reshape(-1, 2) ** 2, axis=1)))
    if rms > 7:
        raise ValueError("Carton fit inconsistent with rim")
    return result.x, rms


def cloud(depth, T, K):
    v, u = np.indices(depth.shape)
    rays = np.stack((u, v, np.ones_like(u)), 2) @ np.linalg.inv(K).T
    return (rays * depth[:, :, None]) @ T[:3, :3].T + T[:3, 3]


def table_pose(depth, K):
    p = cloud(depth, np.eye(4), K)[270:400, 215:458].reshape(-1, 3)
    p = p[p[:, 2] > 0]
    for _ in range(4):
        if len(p) < 5000:
            raise ValueError("No table depth")
        normal = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][-1]
        if normal[2] > 0:
            normal = -normal
        height = -p.mean(0) @ normal
        p = p[abs(p @ normal + height) < 0.010]
    left = np.cross(normal, [0, -1, 0])
    left /= np.linalg.norm(left)
    T = np.eye(4)
    T[:3, :3] = [np.cross(left, normal), left, normal]
    T[2, 3] = height
    return T


def fit_targets(depth, empty, T, K):
    xyz = cloud(depth, T, K)
    v, u = np.indices(depth.shape)
    xy = []
    for name, region in (("maroon", u < 240), ("orange", u > 470)):
        mask = (
            region
            & (v < 185)
            & (empty - depth > 0.02)
            & (depth > 0)
            & (xyz[:, :, 2] > 0.01)
            & (xyz[:, :, 2] < 0.34)
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        if len(stats) < 2:
            raise ValueError("Missing " + name)
        mask = labels == (1 + stats[1:, 4].argmax())
        high = xyz[mask & (xyz[:, :, 2] > 0.24)]
        if len(high) < 100:
            raise ValueError("Insufficient cap depth")
        center = np.median(high[:, :2], axis=0)
        for _ in range(3):
            center = refine_center(center, mask, PROFILES[name][1], T, K)
        xy.append(center)
    return np.array(xy)


def outline_points(sim, m, side):
    ids = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(side + "_")]
    mask = np.isin(sim.geom, ids).astype("uint8")
    v, u = np.where(mask - cv2.erode(mask, np.ones((3, 3), np.uint8)))
    keep = (v < 475) & (u > 5) & (u < 634)
    return np.column_stack((u[keep], v[keep])), sim.depth[v[keep], u[keep]]


def edges(image):
    return cv2.distanceTransform(255 - cv2.Canny(image, 45, 115), cv2.DIST_L2, 5)


def distances(dt, uv):
    from scipy.ndimage import map_coordinates

    return map_coordinates(dt.astype(float), uv.T[::-1], order=1, mode="nearest")


def fit_base(dt, uv, z, T, K):
    xyz = (np.c_[uv, np.ones(len(z))] @ np.linalg.inv(K).T * z[:, None]) @ T[:3, :3].T + T[:3, 3]

    def cost(x):
        return np.r_[distances(dt, project(xyz + np.r_[x, 0], T, K)), np.tile(x / 0.002, 40)]

    return least_squares(cost, np.zeros(2), bounds=(-0.025, 0.025), loss="soft_l1", f_scale=4).x


def wrist_points(layout, i):
    xy = layout["bottle_xy_m"][i + 1]
    corner = rim([*layout["bin_xy_m"], layout["bin_yaw_rad"]])[1 + i]
    return np.array([[*xy, 0], [*xy, 0.215 if not i else 0.23], corner, [*corner[:2], 0]])


def fit_wrist(env, scenes, layout, i, side, delta):
    role = ROLES[i + 1]
    kw = np.array(layout["profiles"][role]["K"])
    cam = body_pose(env.data, side + "_camera")
    flange = body_pose(env.data, side + "_gripper")

    def adjusted(x):
        corrected = cam.copy()
        corrected[:3, :3] = cam[:3, :3] @ Rotation.from_rotvec(x[:3]).as_matrix()
        corrected[:3, 3] += np.r_[delta, 0] + x[3:]
        return corrected

    def residual(j, pose):
        # The effective mount is fitted to native 640x480 RGB pixels.
        return project(wrist_points(scenes[j], i), pose, kw) - LANDMARKS[j][i]

    def cost(x):
        return np.r_[residual(0, adjusted(x)).ravel() / 6, x / np.repeat([0.04, 0.005], 3)]

    x = least_squares(cost, np.zeros(6), loss="soft_l1").x
    flange[:2, 3] += delta
    mount = np.linalg.inv(flange) @ adjusted(x)

    def rms(pose):
        return np.sqrt(np.mean((residual(1, pose) ** 2).sum(1)))

    return mount, dict(
        base_delta_mm=delta * 1000,
        wrist_holdout_before_px=rms(cam),
        wrist_holdout_after_px=rms(adjusted(x)),
    )


def object_tiles(bgr):
    # Hand-traced masks, restricted to the Dec 30 objects. No surrounding room pixels.
    polygons = [
        [
            (111, 0),
            (138, 0),
            (148, 27),
            (170, 38),
            (180, 58),
            (206, 116),
            (199, 136),
            (179, 144),
            (160, 138),
            (120, 62),
            (120, 36),
        ],
        [
            (600, 0),
            (632, 0),
            (635, 11),
            (625, 31),
            (623, 53),
            (601, 78),
            (573, 130),
            (552, 140),
            (530, 128),
            (527, 113),
            (559, 47),
            (578, 27),
        ],
        [(301, 47), (419, 47), (428, 208), (420, 237), (301, 237), (297, 207)],
    ]
    tiles = []
    for poly, (x, y) in zip(polygons, [(96, 0), (496, 0), (288, 16)], strict=True):
        mask = np.zeros(bgr.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.int32(poly)], 255)
        masked = cv2.bitwise_and(bgr, bgr, mask=mask)
        tiles.append(np.dstack([masked, mask])[y : y + 224, x : x + 144])
    return cv2.resize(np.hstack(tiles), (216, 112), interpolation=cv2.INTER_AREA)


def fit(old, empty, current, out):
    layout = json.loads((Path(__file__).parents[2] / "examples/bottles.json").read_text())
    layout["pack05"] = True
    frames = []
    for root in (old, empty, current):
        row = []
        for role, folder, serial in zip(ROLES, FOLDERS, SERIALS, strict=True):
            meta, z, bgr = read(root, folder)
            k = [[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]]
            if meta["serial"] != serial or not np.allclose(
                k, layout["profiles"][role]["K"], atol=0.001
            ):
                raise ValueError("Unexpected camera " + role)
            row.append((meta, z, bgr))
        frames.append(row)
    K = np.array(layout["profiles"]["top"]["K"])
    T = table_pose(frames[1][0][1], K)
    layout["top_pose"] = T
    current_depth = frames[2][0][1]
    patch = cloud(current_depth, T, K)[270:400, 215:458, 2]
    report = dict(table_holdout_median_abs_mm=np.median(abs(patch)) * 1000)
    if report["table_holdout_median_abs_mm"] > 8:
        raise ValueError("Table moved")
    scenes = []
    for j in range(2):
        scene = deepcopy(layout)
        box, rms = fit_box(RIMS[j], T, K, [*layout["bin_xy_m"], layout["bin_yaw_rad"]])
        scene.update(bin_xy_m=box[:2], bin_yaw_rad=box[2])
        if j:
            scene["bottle_xy_m"][1:3] = fit_targets(current_depth, frames[1][0][1], T, K).tolist()
        report[("original", "current")[j] + "_rim_rms_px"] = rms
        scenes.append(scene)
    target = scenes[1]
    target["previous_xy_m"] = layout["bottle_xy_m"][1:3]
    target.pop("observed_p98_m")
    env = Env(build_xml(target), target["q"])
    env.model.vis.quality.shadowsize = 512
    before = render(env, "top")
    target["wrist_mounts"] = {}
    for i, side in enumerate(("left", "right")):
        uv, z = outline_points(before, env.model, side)
        delta = fit_base(edges(frames[1][0][2]), uv, z, T, K)
        target["base_xyz_m"][i][:2] += delta
        mount, report[side] = fit_wrist(env, scenes, layout, i, side, delta)
        target["wrist_mounts"][ROLES[i + 1]] = mount
    after = Env(build_xml(target), target["q"])
    after.model.vis.quality.shadowsize = 512
    for key, sim in [("before", before), ("after", render(after, "top"))]:
        for side in ("left", "right"):
            pts, _ = outline_points(sim, after.model, side)
            report[side]["outline_holdout_" + key + "_px"] = distances(
                edges(frames[2][0][2]), pts
            ).mean()
    out.mkdir(parents=True, exist_ok=True)
    # Real images are kept local. Render from the fitted FK and camera transforms.
    for j, role in enumerate(ROLES):
        result = render(after, role)
        real = frames[2][j][2]
        overlay = real.copy()
        for name in ("maroon", "orange", "carton"):
            ids = np.where(after.model.geom_bodyid == after.model.body(name).id)[0]
            mask = np.isin(result.geom, ids).astype(np.uint8)
            contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(overlay, contour, -1, (40, 255, 40), 1)
        if role == "top":
            for side in ("left", "right"):
                pts, _ = outline_points(result, after.model, side)
                overlay[pts[:, 1], pts[:, 0]] = (255, 255, 0)
        if not cv2.imwrite(
            str(out / (role + ".jpg")), np.hstack([overlay, result.rgb[:, :, ::-1]])
        ):
            raise OSError("Cannot write calibration comparison")
    cv2.imwrite(str(out / "objects.png"), object_tiles(frames[2][0][2]))
    write_json(out / "station.json", target)
    write_json(out / "metrics.json", report)
    print((out / "metrics.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "empty", "current", "out"):
        p.add_argument(key, type=Path)
    fit(**vars(p.parse_args()))
