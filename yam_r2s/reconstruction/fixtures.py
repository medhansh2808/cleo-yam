"""Synthetic static stops, with independent planar image formation and known station geometry."""

import cv2
import numpy as np
from r2s2r.real2sim.calibration.extrinsics import inverse, make_pose, project, rodrigues

from yam_r2s.reconstruction.calibration import NOMINAL
from yam_r2s.reconstruction.recording import RIG, ROLES, SIDES, Frame, Stop, write_json
from yam_r2s.reconstruction.vision import render
from yam_r2s.simulation.station import Chain, Env, body_pose, scene_xml


def truth(chain):
    chain.frames([np.zeros(6)], (chain.wrist,))
    data = chain.data
    bases = {
        a.name: make_pose(np.eye(3), np.array(a.base_position) + [-0.24, -0.085, 0])
        for a in RIG.arms
    }
    mounts = dict(top=bases["left"] @ body_pose(data, "top_camera"))
    for s in SIDES:
        mounts[s + "_wrist"] = inverse(body_pose(data, s + "_gripper")) @ body_pose(
            data, s + "_camera"
        )
    profiles = {
        r: dict(
            shape=[480, 848],
            serial="synthetic-" + r,
            K=[[715, 0, 409.2], [0, 704, 250.3], [0, 0, 1]]
            if r == "top"
            else [[435, 0, 432.1], [0, 441, 233.7], [0, 0, 1]],
        )
        for r in ROLES
    }
    return dict(
        spec="yam.calibration/v1", source="synthetic", profiles=profiles, mounts=mounts, bases=bases
    )


def board_frame(profile, T, t):
    board = NOMINAL.boards["A"]
    sheet = board.cv_board().generateImage((1400, 1000))
    w, h = board.squares_x * board.square_m, board.squares_y * board.square_m
    xyz = np.array([[0, 0, 0], [w, 0, 0], [w, -h, 0], [0, -h, 0]])
    k = np.array(profile["K"])
    uv = project(k, inverse(T), xyz)
    H, W = profile["shape"]
    src = np.array([[0, 0], [1400, 0], [1400, 1000], [0, 1000]], np.float32) - 0.5
    warp = cv2.getPerspectiveTransform(src, (uv * 2 + 0.5).astype(np.float32))
    drawn = cv2.warpPerspective(sheet, warp, (W * 2, H * 2), borderValue=215)
    gray = cv2.resize(drawn, (W, H), interpolation=cv2.INTER_AREA)
    v, u = np.indices((H, W))
    dz = T[2, 0] * (u - k[0, 2]) / k[0, 0] + T[2, 1] * (v - k[1, 2]) / k[1, 1] + T[2, 2]
    depth = np.divide(-T[2, 3], dz, out=np.zeros_like(dz), where=dz < -0.1)
    return Frame(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB),
        depth.astype(np.float32),
        k,
        profile["serial"],
        t,
        {},
    )


def fixture_scene(cal):
    table = dict(
        T=make_pose(np.eye(3), [0.10, -0.085, -0.02]),
        size=[0.94, 1.10, 0.04],
        rgb=[0.51, 0.48, 0.43],
    )
    boxes = [
        dict(T=make_pose(rodrigues([0, 0, yaw]), [x, y, h / 2]), size=[w, d, h], rgb=rgb)
        for x, y, yaw, w, d, h, rgb in [
            (0.075, -0.025, 0.39, 0.086, 0.044, 0.055, [0.83, 0.16, 0.11]),
            (0.19, -0.145, -0.52, 0.075, 0.05, 0.073, [0.1, 0.28, 0.85]),
        ]
    ]
    q = np.array([[-0.71, 1.5, 1.6, -1.1, 0, 0, 0.8], [0.71, 1.5, 1.6, -1.1, 0, 0, 0.8]])
    env = Env(scene_xml(cal, table, boxes), q)
    frames = {}
    for role, p in cal["profiles"].items():
        view = render(env, role)
        frames[role] = [
            Frame(view.rgb, view.depth, np.array(p["K"]), p["serial"], 20_000_000_000, {})
        ]
    return Stop("scene", "synthetic", q, frames, {}), table, boxes


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    chain = Chain()
    cal = truth(chain)
    rng = np.random.default_rng(14)
    write_json(folder / "board.json", NOMINAL.boards["A"].record())
    for i in range(13):
        t = i * 10**9
        frames = {"top": [board_frame(cal["profiles"]["top"], cal["mounts"]["top"], t)]}
        rows = []
        for j, s in enumerate(SIDES):
            role = s + "_wrist"
            q = np.array([(-1 if j == 0 else 1) * 0.705, 1.47, 1.61, -1.07, 0.0, 0.0])
            q += rng.uniform(-1, 1, 6) * [0.13, 0.12, 0.09, 0.12, 0.24, 0.55]
            fk = chain.frames([q], (chain.wrist,))[chain.wrist][0]
            T = cal["bases"][s] @ fk @ cal["mounts"][role]
            frames[role] = [board_frame(cal["profiles"][role], T, t)]
            rows.append([*q, 0.8])
        Stop("fit" if i < 10 else "holdout", "synthetic", rows, frames, {}).save(
            folder / "stops" / f"{i:02}"
        )
    scene, table, boxes = fixture_scene(cal)
    scene.save(folder / "scene")
    write_json(folder / "truth.json", dict(calibration=cal, table=table, boxes=boxes))
