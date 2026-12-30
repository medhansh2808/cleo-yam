import json

import numpy as np
import pytest
from r2s2r.real2sim.assembly.silhouette import project
from r2s2r.real2sim.calibration.extrinsics import make_pose, rodrigues

from yam_r2s.reconstruction.calibration import calibrate, solve
from yam_r2s.reconstruction.fixtures import fixture
from yam_r2s.reconstruction.geometry import reconstruct
from yam_r2s.reconstruction.pipeline import build, load_env
from yam_r2s.reconstruction.recording import ROLES, Stop
from yam_r2s.reconstruction.vision import compare, render
from yam_r2s.simulation.station import Env, scene_xml


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fixture") / "lab"
    fixture(folder)
    fit = calibrate(folder / "stops", folder / "board.json", folder / "fit")
    truth = json.loads((folder / "truth.json").read_text())
    return folder, fit, truth


def test_hand_eye_and_holdout(lab):
    folder, fit, truth = lab
    for key in ("mounts", "bases"):
        for role, T in fit[key].items():
            delta = np.linalg.inv(truth["calibration"][key][role]) @ T
            assert np.linalg.norm(delta[:3, 3]) < 0.006
            assert np.linalg.norm(delta[:3, :3] - np.eye(3)) < 0.012
    for r in ROLES:
        assert fit["errors"][r]["holdout"]["rms_px"] < 0.6
    observations = json.loads((folder / "fit/observations.json").read_text())
    for v in observations["views"]:
        if v["kind"] == "holdout":
            for board in v["corners"].values():
                board["pixels"] = (np.array(board["pixels"]) + [10, 0]).tolist()
    other = solve(observations, fit["profiles"])
    assert other["errors"]["left_wrist"]["holdout"]["rms_px"] > 9
    np.testing.assert_allclose(other["bases"]["left"], fit["bases"]["left"])
    for v in observations["views"]:
        v["q_rad"] = [0] * 6
    with pytest.raises(ValueError, match="rotation"):
        solve(observations, fit["profiles"])


def test_calibrated_render_projection(lab):
    folder, _, truth = lab
    cal = truth["calibration"]
    stop = Stop.load(folder / "scene")
    # A small target at known world coordinates checks optical signs, focal length
    # and principal point independently of backprojection or image registration.
    env = Env(scene_xml(cal, None, []), stop.q)
    T = env.camera_pose("top")
    point = T[:3, 3] + T[:3, :3] @ np.array([0.145, -0.105, 0.51])
    box = dict(T=make_pose(T[:3, :3], point), size=[0.04, 0.04, 0.002], rgb=[1, 0, 0])
    env = Env(scene_xml(cal, None, [box]), stop.q)
    view = render(env, "top")
    v, u = np.nonzero(view.geom == env.model.geom("object_0").id)
    k = cal["profiles"]["top"]["K"]
    px, z = project(k, T, [point])
    np.testing.assert_allclose([u.mean(), v.mean()], px[0], atol=0.8)
    # Off-axis rays can strike a side before they reach the front or back face.
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(k).T
    center = T[:3, :3].T @ (point - T[:3, 3])
    assert center[2] == pytest.approx(z[0])
    half = np.array(box["size"]) / 2
    entry = np.minimum((center - half) / rays, (center + half) / rays).max(axis=1)
    np.testing.assert_allclose(view.depth[v, u], entry, atol=1e-5)
    assert abs(np.ptp(u) + 1 - k[0][0] * 0.04 / 0.509) < 1.5


def test_scene_and_metrics(lab):
    folder, _, truth = lab
    path = folder / "result"
    cal = folder / "fit/calibration.json"
    report = build(cal, folder / "scene", path)
    assert report["source"] == "synthetic"
    metrics = report["views"]["right_wrist"]
    assert not metrics["used_for_geometry"]
    assert metrics["object_iou"] > 0.85
    assert metrics["depth_mae_m"] < 0.003 and metrics["edge_chamfer_px"] < 4
    scene = json.loads((path / "scene.json").read_text())
    assert len(scene["boxes"]) == 2
    assert scene["table"]["rms_m"] < 0.001
    for box, target in zip(
        sorted(scene["boxes"], key=lambda b: b["size"][2]), truth["boxes"], strict=True
    ):
        np.testing.assert_allclose(
            np.array(box["T"])[:3, 3], np.array(target["T"])[:3, 3], atol=0.005
        )
        np.testing.assert_allclose(sorted(box["size"]), sorted(target["size"]), atol=0.009)
        # Compare long axes modulo the rectangular object's 180-degree symmetry.
        axis = np.array(box["T"])[:3, np.argmax(box["size"][:2])]
        assert abs(axis @ np.array(target["T"])[:3, 0]) > 0.99
    env = load_env(path)
    assert env.model.nq == 30
    np.testing.assert_allclose(env.model.key("capture").qpos, env.data.qpos)
    np.testing.assert_allclose(env.model.key("capture").ctrl, env.data.ctrl)
    assert env.step(env.initial, 250)["contacts"] >= 2
    with np.load(path / "cloud.npz") as cloud:
        assert len(cloud["xyz_m"]) > 10000
    stop = Stop.load(folder / "scene")
    role = "right_wrist"
    frame = stop.frames[role][0]
    view = render(env, role)
    view.depth += 0.04
    view.rgb = np.roll(view.rgb, 20, axis=1)
    worse, _ = compare(
        frame,
        view,
        np.array(scene["views"][role]),
        scene["table"],
        np.zeros_like(frame.depth, bool),
        np.zeros_like(frame.depth, bool),
    )
    assert worse["depth_mae_m"] > 0.03 and worse["edge_chamfer_px"] > metrics["edge_chamfer_px"]
    frame.serial = "swapped"
    stop.save(folder / "incorrect")
    with pytest.raises(ValueError, match="profiles"):
        build(cal, folder / "incorrect", folder / "mismatch")


def test_noisy_tilted_support():
    rng = np.random.default_rng(18)
    xy = rng.uniform(-0.35, 0.35, (15000, 2))
    table = np.column_stack((xy, rng.normal(0, 0.0008, len(xy))))
    top = rng.uniform([0.06, -0.025, 0.048], [0.14, 0.025, 0.052], (900, 3))
    outliers = rng.uniform(-0.4, 0.4, (400, 3))
    points = np.vstack((table, top, outliers)) @ rodrigues([0.03, -0.02, 0]).T
    surface, boxes = reconstruct(points, np.full_like(points, 120))
    assert surface["inliers"] > 14500
    assert len(boxes) == 1
    np.testing.assert_allclose(sorted(boxes[0]["size"]), [0.05, 0.05, 0.08], atol=0.004)
    with pytest.raises(ValueError, match="Insufficient"):
        reconstruct(points[:100], points[:100])
