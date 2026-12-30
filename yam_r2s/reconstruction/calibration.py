"""Estimate world-from-base, world-from-top and flange-from-camera on static stops."""

import cv2
import numpy as np
from r2s2r.real2sim.calibration import charuco, extrinsics

from yam_r2s.reconstruction.recording import ROLES, SIDES, Stop, write_json
from yam_r2s.simulation.station import Chain

NOMINAL = charuco.BoardSet({"A": charuco.Board(7, 5, 0.034, 0.025, "DICT_4X4_50")})
MAP = dict(top="front", left_wrist="left", right_wrist="right")


def corners(boards, detectors, batch):
    images = [cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY) for f in batch]
    found = charuco.board_views(detectors, images)
    kept = {}
    for key, v in found.items():
        ids, px = v["corner_ids"], v["pixels"]
        board = boards.boards[key]
        if (
            len(ids) < charuco.MIN_CORNERS
            or np.linalg.matrix_rank(np.diff(board.corners()[ids], axis=0)) < 2
        ):
            continue
        if charuco.incidence_deg(board, batch[0].K, ids, px) > charuco.MAX_INCIDENCE_DEG:
            continue
        kept[key] = dict(ids=ids, pixels=px, jitter_px=v["jitter_px"])
    return kept


def observations(folder, boards):
    detectors = boards.detectors()
    obs = dict(spec=charuco.OBSERVATIONS_SPEC, boards=boards.record(), views=[])
    profiles = None
    for path in sorted(folder.glob("*/stop.json")):
        stop = Stop.load(path.parent)
        if stop.kind == "scene":
            continue
        if profiles is None:
            profiles = stop.profiles
            obs["source"] = stop.source
            obs["cameras"] = {MAP[r]: dict(K=p["K"], D=[0.0] * 5) for r, p in profiles.items()}
        if profiles != stop.profiles or obs["source"] != stop.source:
            raise ValueError("Mixed sources or camera profiles")
        for role in ROLES:
            cam = MAP[role]
            q = stop.q[1 if cam == "right" else 0, :6]
            points = corners(boards, detectors, stop.frames[role])
            obs["views"].append(
                dict(
                    camera=cam,
                    kind=stop.kind,
                    q_rad=q.tolist(),
                    session=folder.name,
                    label=path.parent.name,
                    image=f"{path.parent.name}/{role}-0.npz",
                    corners=points,
                )
            )
    if profiles is None:
        raise ValueError("No calibration stops")
    return obs, profiles


def solve(obs, profiles):
    chain = Chain()
    if not extrinsics.board_names(obs):
        raise ValueError("No board visible in overhead fit images")
    for side in SIDES:
        views = extrinsics.camera_views(obs, side, ["fit"])
        if len(views) < 4:
            raise ValueError(f"Need four or more usable fit views of {side}")
        fk = chain.frames(views.q, (chain.wrist,))[chain.wrist]
        rotations = fk[:, :3, :3]
        spread = np.linalg.svd((rotations - rotations.mean(0)).reshape(-1, 3), compute_uv=False)
        if spread[-1] < 0.10:
            raise ValueError(f"{side} needs more rotation about different axes")
    fit = extrinsics.calibrate(obs, chain)
    errors = {}
    for role, cam in MAP.items():
        errors[role] = {}
        for kind in ("fit", "holdout"):
            views = fit.views(obs, cam, [kind])
            if not len(views):
                raise ValueError(f"No {kind} corners for {role}")
            poses = fit.camera_poses(cam, views, chain)
            if np.any(poses[:, 2, 3] <= 0):
                raise ValueError(f"{role} solved below the board")
            residual = fit.residuals(cam, views, profiles[role]["K"], chain)
            norms = np.linalg.norm(residual, axis=1)
            errors[role][kind] = dict(
                views=len(views),
                corners=len(norms),
                rms_px=float(np.sqrt(np.mean(norms**2))),
                p95_px=float(np.percentile(norms, 95)),
            )
    return dict(
        spec="yam.calibration/v1",
        source=obs["source"],
        profiles=profiles,
        bases={s: fit.arms[s].T_world_base for s in SIDES},
        mounts=dict(
            top=fit.T_world_front, **{s + "_wrist": fit.arms[s].T_wrist_camera for s in SIDES}
        ),
        boards=dict(zip(fit.boards, fit.layout, strict=True)),
        fit=fit.fit,
        errors=errors,
    )


def calibrate(folder, board_path, out):
    obs, profiles = observations(folder, charuco.BoardSet.load(board_path))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "observations.json", obs)
    cal = solve(obs, profiles)
    cal["parents"] = [str(board_path), str(folder), "observations.json"]
    write_json(out / "calibration.json", cal)
    return cal
