"""Four-bottle research scene. All distances in metres. Simulation only."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from yam_r2s.reconstruction.bottle_fit import fit
from yam_r2s.reconstruction.recording import ROLES, SIDES, write_json
from yam_r2s.reconstruction.vision import render
from yam_r2s.simulation.station import Chain, Env, body_pose, numbers, scene_xml

# Approximate solids from the Dimios45 YAM measurement sheet and Tropicana estimates.
# Segment end height, bottom radius, top radius and colour key, in mm.
PET = [
    (93, 33, 33, 0),
    (129, 33, 26, 1),
    (157, 26, 19.5, 1),
    (187, 19.5, 15.5, 1),
    (210, 18.5, 18.5, 2),
]
PROFILES = {
    "mixed": (0.030, PET, ["bf9434", "b7c1af", "14734e"]),
    "maroon": (
        0.038,
        [
            (180, 40, 40, 0),
            (202, 40, 34, 0),
            (215, 34, 17.5, 0),
            (225, 17.5, 17.5, 0),
            (285, 19, 19, 1),
        ],
        ["8f3746", "711928"],
    ),
    "orange": (
        0.032,
        [
            (32, 35, 38, 0),
            (105, 38, 31, 0),
            (190, 31, 37, 0),
            (212, 37, 32, 0),
            (230, 32, 18, 0),
            (260, 25, 25, 1),
        ],
        ["bc480f", "eee3ce"],
    ),
    "guava": (0.030, PET, ["639343", "b7c1af", "14734e"]),
}
BIN = np.array([0.253, 0.180, 0.130])
WALL = 0.0035


def solid(body, name, kind, pos, mass, rgb, **attributes):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        name=name,
        pos=numbers(pos),
        mass=str(mass),
        rgba=numbers([*rgb, 1]),
        friction="0.8 0.003 0.0001",
        solref="0.005 1",
        priority="2",
        **attributes,
    )


def bottle(root, body, name, profiles):
    mass, parts, palette = profiles[name]
    volumes = []
    start = 0
    for end, a, b, _ in parts:
        volumes.append((end - start) * (a * a + b * b + a * b))
        start = end
    start = 0
    for i, (end, a, b, color) in enumerate(parts):
        key = f"{name}_{i}"
        half = (end - start) / 2000
        if a == b:
            geom = dict(kind="cylinder", size=numbers([a / 1000, half]))
        else:
            # Each shoulder is its own convex hull, preserving graspable waists.
            theta = np.arange(32) * np.pi / 16
            verts = [
                [r * np.cos(t) / 1000, r * np.sin(t) / 1000, z]
                for r, z in [(a, -half), (b, half)]
                for t in theta
            ]
            ET.SubElement(root.find("asset"), "mesh", name=key, vertex=numbers(np.ravel(verts)))
            geom = dict(kind="mesh", mesh=key)
        rgb = np.array(list(bytes.fromhex(palette[color]))) / 255
        solid(
            body,
            key,
            pos=[0, 0, (start + end) / 2000],
            mass=mass * volumes[i] / sum(volumes),
            rgb=rgb,
            **geom,
        )
        start = end


def carton(body):
    length, w, h = BIN
    t = WALL
    pieces = [("floor", [0, 0, t / 2], [length, w, t])]
    for s in (-1, 1):
        pieces.extend(
            [
                (f"end{s}", [s * (length - t) / 2, 0, (h + t) / 2], [t, w, h - t]),
                (f"side{s}", [0, s * (w - t) / 2, (h + t) / 2], [length - 2 * t, t, h - t]),
            ]
        )
    volume = sum(np.prod(size) for _, _, size in pieces)
    for name, pos, size in pieces:
        solid(
            body,
            name,
            "box",
            pos,
            0.140 * np.prod(size) / volume,
            [0.69, 0.50, 0.26],
            size=numbers(np.array(size) / 2),
        )


def _surface_textures(root, world, seed):
    """Add visual-only materials to the table and bottle labels."""
    rng = np.random.default_rng([seed, 805])
    asset = root.find("asset")
    for label in ("table", "bottles"):
        shade = rng.uniform(0.79, 0.97)
        ET.SubElement(
            asset,
            "texture",
            name=label,
            type="2d",
            builtin="checker",
            width="64",
            height="64",
            rgb1="1 1 1",
            rgb2=numbers([shade] * 3),
        )
        repeat = rng.uniform(2, 10, 2)
        ET.SubElement(
            asset,
            "material",
            name=label,
            texture=label,
            texrepeat=numbers(repeat),
            specular=str(rng.uniform(0.02, 0.35)),
        )
    world.find("geom[@name='table']").set("material", "table")
    for name in PROFILES:
        for geom in world.find(f"body[@name='{name}']").findall("geom"):
            geom.set("material", "bottles")


def build_xml(layout, profiles=PROFILES, case=None):
    if layout["spec"] != "cleo.bottles/v1":
        raise ValueError("Unexpected layout")
    chain = Chain()
    chain.frames([np.zeros(6)], (chain.wrist,))
    mounts = {"top": layout["top_pose"]}
    bases = {}
    for side, xyz in zip(SIDES, layout["base_xyz_m"], strict=True):
        bases[side] = np.eye(4)
        bases[side][:3, 3] = xyz
        mounts[side + "_wrist"] = np.linalg.inv(
            body_pose(chain.data, side + "_gripper")
        ) @ body_pose(chain.data, side + "_camera")
    mounts.update(layout.get("wrist_mounts", {}))
    table_pose = np.eye(4)
    table_pose[:3, 3] = [0.161, -0.017, -0.010]
    table = dict(T=table_pose, size=[0.8, 1.6, 0.02], rgb=[0.68, 0.71, 0.66])
    root = ET.fromstring(
        scene_xml(dict(mounts=mounts, bases=bases, profiles=layout["profiles"]), table, [])
    )
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        if geom.get("group") == "1":
            color = ".58 .60 .60" if "camera" in geom.get("mesh", "") else ".10 .13 .14"
            geom.set("rgba", color + " 1")
    visual = root.find("visual")
    ET.SubElement(visual, "headlight", ambient=".52 .52 .52", diffuse=".4 .4 .4")
    world.find("light").set("diffuse", ".36 .36 .36")
    ET.SubElement(
        root.find("asset"),
        "texture",
        type="skybox",
        builtin="flat",
        rgb1=".43 .49 .49",
        width="64",
        height="64",
    )
    for name, xy in zip(PROFILES, layout["bottle_xy_m"], strict=True):
        body = ET.SubElement(world, "body", name=name, pos=numbers([*xy, 0.0005]))
        ET.SubElement(body, "freejoint", name=name)
        if layout.get("pack05") and name in ("mixed", "guava"):
            # Preserve Pack04 teacher state indexing without any distractor geometry.
            body.set("gravcomp", "1")
            ET.SubElement(body, "inertial", pos="0 0 0", mass="0.03", diaginertia=".001 .001 .001")
            continue
        bottle(root, body, name, profiles)
        if case:
            for geom in body.findall("geom"):
                geom.set("friction", numbers([case["bottles"][name]["friction"], 0.003, 0.0001]))
    yaw = layout["bin_yaw_rad"] / 2
    body = ET.SubElement(
        world,
        "body",
        name="carton",
        pos=numbers([*layout["bin_xy_m"], 0.0005]),
        quat=numbers([np.cos(yaw), 0, 0, np.sin(yaw)]),
    )
    ET.SubElement(body, "freejoint", name="carton")
    carton(body)
    if case:
        for geom in body.findall("geom"):
            geom.set("mass", str(float(geom.get("mass")) * case["carton_mass_kg"] / 0.140))
    if case and "texture_seed" in case:
        _surface_textures(root, world, case["texture_seed"])
    return ET.tostring(root, encoding="unicode")


def score_frame(env, targets):
    """Return placement diagnostics. Require persistent success in a rollout."""
    if len(set(targets)) != 2 or len(targets) != 2 or not set(targets) <= PROFILES.keys():
        raise ValueError("Choose two distinct bottle names")
    m, d = env.model, env.data
    box = body_pose(d, "carton")
    support = set()
    touching = set()
    for contact in d.contact:
        if contact.efc_address < 0:
            continue
        for a, b in (contact.geom, contact.geom[::-1]):
            name = m.body(m.geom_bodyid[a]).name
            if m.geom(b).name == "floor":
                support.add(name)
            if m.body(m.geom_bodyid[b]).name not in {*PROFILES, "carton", "world"}:
                touching.add(name)
    placed = []
    for name, (_, parts, _) in getattr(env, "profiles", PROFILES).items():
        local = np.linalg.inv(box) @ body_pose(d, name)
        radius = max(max(a, b) for _, a, b, _ in parts) / 1000
        xy = local[:2, 3]
        edge = xy + local[:2, 2] * BIN[2]
        if (
            name in support
            and name not in touching
            and local[2, 2] > 0.98
            and box[2, 2] > 0.98
            and np.all(np.maximum(abs(xy), abs(edge)) + radius < BIN[:2] / 2 - WALL)
        ):
            placed.append(name)
    return dict(
        placed=placed,
        robot_contact=sorted(touching & PROFILES.keys()),
        exact_pair=set(placed) == set(targets),
    )


class PairGoal:
    """Sample once per 20 Hz control step. Create a fresh evaluator after reset."""

    def __init__(self, targets):
        self.targets = tuple(targets)
        self.since = None
        self.last = None

    def update(self, env):
        result = score_frame(env, self.targets)
        now = env.data.time
        if self.last is not None and not 0 < now - self.last <= 0.050001:
            self.since = None
        self.last = now
        stable = True
        for name in (*self.targets, "carton"):
            v = env.data.joint(name).qvel
            if np.linalg.norm(v[:3]) > 0.02 or np.linalg.norm(v[3:]) > 0.2:
                stable = False
        if result["exact_pair"] and stable:
            if self.since is None:
                self.since = now
        else:
            self.since = None
        result["success"] = self.since is not None and now - self.since >= 0.5 - 1e-8
        return result


def compare_top(env, sim, reference):
    regions, z, rgb = reference
    measured = regions > 0
    masks = {}
    for name in PROFILES:
        ids = np.where(env.model.geom_bodyid == env.model.body(name).id)[0]
        masks[name] = np.isin(sim.geom, ids)
    pred = np.logical_or.reduce(list(masks.values()))

    def iou(a, b):
        return float((a & b).sum() / (a | b).sum())

    common = measured & pred & (sim.depth > 0)
    metrics = dict(
        source="overhead fit frame, not held out",
        bottle_iou=iou(pred, measured),
        per_bottle_iou={n: iou(mask, regions == i) for i, (n, mask) in enumerate(masks.items(), 1)},
        overlap_pixels=int(common.sum()),
        overlap_depth_mae_m=float(np.abs(sim.depth[common] - z[common]).mean())
        if common.any()
        else None,
    )
    overlay = rgb.copy()
    overlay[measured & ~pred] = [0, 80, 255]
    overlay[pred & ~measured] = [255, 170, 0]
    overlay[common] = [80, 185, 70]
    return metrics, np.hstack([rgb, sim.rgb[:, :, ::-1], overlay])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--layout", type=Path)
    src.add_argument("--pair", nargs=2, type=Path, metavar=("BOTTLES", "BACKGROUND"))
    parser.add_argument("--view", action="store_true", help="Open a passive MuJoCo viewer")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    reference = None
    if args.pair:
        layout, reference = fit(*args.pair, out, [parts for _, parts, _ in PROFILES.values()])
    else:
        layout = json.loads(args.layout.read_text())
        write_json(out / "layout.json", layout)
    xml = build_xml(layout)
    env = Env(xml, layout["q"])
    root = ET.fromstring(xml)
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="capture",
        qpos=numbers(env.data.qpos),
        ctrl=numbers(env.data.ctrl),
    )
    ET.ElementTree(root).write(out / "scene.xml", encoding="unicode")
    report = dict(initial_contacts=env.data.ncon)
    initial = env.observe()["objects"]
    settled = env.step(env.initial, 1000)["objects"]
    report["drift_xy_m_2s"] = np.linalg.norm(settled[:, :2] - initial[:, :2], axis=1)
    report["settled_contacts"] = env.data.ncon
    report["max_penetration_m"] = max([0.0] + [-c.dist for c in env.data.contact])
    for role in ROLES:
        sim = render(env, role)
        if not cv2.imwrite(str(out / f"{role}.png"), sim.rgb[:, :, ::-1]):
            raise OSError("Render write failed")
        if role == "top" and reference is not None:
            report["fit"], strip = compare_top(env, sim, reference)
            if not cv2.imwrite(str(out / "alignment.png"), strip):
                raise OSError("Comparison write failed")
    write_json(out / "validation.json", report)
    print((out / "validation.json").read_text())
    if args.view:
        import time

        import mujoco.viewer

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.27, 0, 0.13]
            viewer.cam.distance = 1.35
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -45
            viewer.opt.geomgroup[3] = 0
            while viewer.is_running():
                start = time.monotonic()
                env.step(env.initial, 10)
                viewer.sync()
                time.sleep(max(0, 0.02 - time.monotonic() + start))


if __name__ == "__main__":
    main()
