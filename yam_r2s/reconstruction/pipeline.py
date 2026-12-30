"""Offline reconstruction from static burst recordings, with explicit fit and audit roles."""

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from r2s2r.real2sim.assembly.silhouette import grown

from yam_r2s.reconstruction.geometry import cloud, reconstruct
from yam_r2s.reconstruction.recording import ROLES, Frame, Stop, write_json
from yam_r2s.reconstruction.vision import compare, render
from yam_r2s.simulation.station import Env, Physics, numbers, scene_xml


def aggregate(batch):
    first = batch[0]
    if len(batch) == 1:
        return first
    rgb = np.median([f.rgb for f in batch], axis=0).astype(np.uint8)
    z = np.stack([f.depth for f in batch])
    median = np.ma.median(np.ma.masked_equal(z, 0), axis=0).filled(0)
    return Frame(rgb, median, first.K, first.serial, first.host_ns, first.metadata)


def build(
    cal_path: Path,
    stop_path: Path,
    out: Path,
    roles=("top", "left_wrist"),
    params: Physics | None = None,
):
    params = params or Physics()
    cal = json.loads(cal_path.read_text())
    stop = Stop.load(stop_path)
    if (
        cal["spec"] != "yam.calibration/v1"
        or stop.kind != "scene"
        or cal["source"] != stop.source
        or cal["profiles"] != stop.profiles
    ):
        raise ValueError("Scene source or camera profiles do not match calibration")
    if not roles or not set(roles) <= set(ROLES) or len(set(roles)) != len(roles):
        raise ValueError("Invalid reconstruction views")
    bare = Env(scene_xml(cal, None, [], params), stop.q)
    frames = {r: aggregate(batch) for r, batch in stop.frames.items()}
    masks = {r: grown(render(bare, r).geom >= 0, 4) for r in ROLES}
    views = {r: bare.camera_pose(r) for r in ROLES}
    clouds = [cloud(frames[r], views[r], masks[r]) for r in roles]
    points, colors = (np.concatenate(x) for x in zip(*clouds, strict=True))
    table, boxes = reconstruct(points, colors)
    xml = scene_xml(cal, table, boxes, params)
    env = Env(xml, stop.q)
    out.mkdir(parents=True, exist_ok=False)
    # Standard MuJoCo tools can load key 0 without a Python-side joint mapping.
    root = ET.fromstring(xml)
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="capture",
        qpos=numbers(env.data.qpos),
        ctrl=numbers(env.data.ctrl),
    )
    ET.ElementTree(root).write(out / "scene.xml", encoding="unicode")
    np.savez_compressed(out / "cloud.npz", xyz_m=points, rgb=colors)
    write_json(
        out / "scene.json",
        dict(
            spec="yam.scene/v1",
            source=stop.source,
            parents=[str(cal_path), str(stop_path)],
            q=stop.q,
            views=views,
            table=table,
            boxes=boxes,
            physics=asdict(params),
            reconstruction_roles=roles,
        ),
    )
    report = dict(
        spec="yam.validation/v1",
        source=stop.source,
        scene="scene.json",
        initial_contacts=int(env.data.ncon),
        max_initial_penetration_m=max([0.0] + [-float(c.dist) for c in env.data.contact]),
        views={},
    )
    ids = [env.model.geom(f"object_{i}").id for i in range(len(boxes))]
    for r in ROLES:
        sim = render(env, r)
        metrics, strip = compare(frames[r], sim, views[r], table, np.isin(sim.geom, ids), masks[r])
        report["views"][r] = dict(used_for_geometry=r in roles, **metrics)
        np.savez_compressed(out / f"{r}.npz", rgb=sim.rgb, depth=sim.depth, geom=sim.geom)
        if not cv2.imwrite(str(out / f"{r}.png"), strip[:, :, ::-1]):
            raise OSError("Could not write comparison image")
    write_json(out / "validation.json", report)
    return report


def load_env(folder):
    scene = json.loads((folder / "scene.json").read_text())
    if scene["spec"] != "yam.scene/v1":
        raise ValueError("Unsupported scene")
    return Env((folder / "scene.xml").read_text(), scene["q"])
