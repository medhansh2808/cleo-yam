"""Compose the local I2RT station with drives, calibrated optical frames and free boxes."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from i2rt.robot_models import motor_params
from openpi_control.camera_poses import CameraExtrinsic

from yam_r2s.reconstruction.recording import ROLES, SIDES, state_array

NAME = "yam_station_linear_4310_d405"
MODELS = Path(motor_params.__file__).parent
STATION = MODELS / "station" / NAME / f"{NAME}.xml"
OPEN = 0.0475  # one slider, metres
CAM_BODIES = dict(top="top_camera", left_wrist="left_camera", right_wrist="right_camera")


def numbers(a):
    return " ".join(map(str, a))


def pose(T):
    extrinsic = CameraExtrinsic.from_matrix("pose", "parent", np.asarray(T))
    if np.linalg.det(extrinsic.matrix[:3, :3]) < 0:
        raise ValueError("Reflected pose")
    return dict(pos=numbers(extrinsic.position), quat=numbers(extrinsic.rotation_wxyz))


def body_pose(data, name):
    b = data.body(name)
    T = np.eye(4)
    T[:3, :3] = b.xmat.reshape(3, 3)
    T[:3, 3] = b.xpos
    return T


class Chain:
    """InSpatio chain adapter. Both station arms have identical base-relative FK."""

    wrist = "left_gripper"
    dof = 6

    def __init__(self):
        self.model = mj.MjModel.from_xml_path(str(STATION))
        self.data = mj.MjData(self.model)

    def frames(self, q, names):
        if tuple(names) != (self.wrist,):
            raise ValueError("Only flange FK is needed")
        out = []
        for angles in q:
            self.data.qpos[:6] = angles
            mj.mj_kinematics(self.model, self.data)
            out.append(body_pose(self.data, self.wrist))
        return {self.wrist: np.array(out)}


@dataclass(frozen=True)
class Physics:
    density: float = 600.0
    friction: float = 0.8
    gain_scale: float = 1.0
    damping_scale: float = 1.0
    jaw_kp: float = 12000.0
    jaw_kv: float = 900.0

    def __post_init__(self):
        if any(not np.isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("Expected finite positive physical parameters")


def _drives(root, params):
    for pair in root.findall("equality/joint"):
        pair.attrib.update(solref="0.004 1", solimp="0.99 0.999 0.001")
    for body in root.iter("body"):
        if "_tip_" in body.get("name", ""):
            for geom in body.findall("geom"):
                if geom.get("group") == "3":
                    geom.attrib.update(solref="0.005 1", priority="1")
    gains = yaml.safe_load((MODELS.parent / "robots/config/yam_v1.yml").read_text())
    actuators = ET.SubElement(root, "actuator")
    for side in SIDES:
        for i in range(7):
            key = f"joint{i + 1}"
            name = f"{side}_{key}"
            j = root.find(f".//joint[@name='{name}']")
            if i < 6:
                dyn = motor_params.arm_joint(key)
                kp, kv = gains["kp"][i], gains["kd"][i]
                limit = dyn.effort
            else:
                dyn = motor_params.gripper_finger("linear_4310")
                kp, kv = params.jaw_kp, params.jaw_kv
                limit = min(100.0, dyn.effort)
            j.attrib.update(
                armature=str(dyn.armature),
                frictionloss=str(dyn.friction),
                damping=str(dyn.damping * params.damping_scale),
            )
            ET.SubElement(
                actuators,
                "position",
                name=name,
                joint=name,
                kp=str(kp * params.gain_scale),
                kv=str(kv),
                ctrlrange=j.get("range"),
                forcerange=f"{-limit} {limit}",
            )
    # Simulate ideal gravity compensation on the robot links only.
    for body in root.iter("body"):
        body.set("gravcomp", "1")


def scene_xml(cal, table, boxes, params=Physics()):
    # I2RT's header contains a double hyphen, invalid in a strict XML comment.
    xml = STATION.read_text()
    root = ET.fromstring(xml[xml.index("<mujoco ") :])
    root.find("compiler").set("meshdir", str(STATION.parent.resolve()))
    ET.SubElement(root, "option", integrator="implicitfast", timestep="0.002", cone="elliptic")
    _drives(root, params)
    world = root.find("worldbody")
    left = world.find("body")
    for name in ("right_base", "top_camera"):
        node = left.find(f"body[@name='{name}']")
        left.remove(node)
        world.append(node)
    for side in SIDES:
        world.find(f"body[@name='{side}_base']").attrib.update(**pose(cal["bases"][side]))
    visual = ET.SubElement(root, "visual")
    sizes = [c["shape"] for c in cal["profiles"].values()]
    ET.SubElement(
        visual,
        "global",
        offwidth=str(max(w for h, w in sizes)),
        offheight=str(max(h for h, w in sizes)),
    )
    ET.SubElement(visual, "quality", offsamples="0")
    ET.SubElement(visual, "map", znear="0.008", zfar="5")
    for role in ROLES:
        mount = world.find(f".//body[@name='{CAM_BODIES[role]}']")
        mount.attrib.update(**pose(cal["mounts"][role]))
        p = cal["profiles"][role]
        h, w = p["shape"]
        k = np.array(p["K"])
        # OpenCV integer pixel centres and optical (+X right, +Y down, +Z forward)
        # to MuJoCo offsets from sensor centre and (+X right, +Y up, -Z forward).
        ET.SubElement(
            mount,
            "camera",
            name=role,
            quat="0 1 0 0",
            resolution=f"{w} {h}",
            sensorsize=f"{w} {h}",
            focalpixel=numbers(k.diagonal()[:2]),
            principalpixel=numbers([w / 2 - k[0, 2] - 0.5, h / 2 - k[1, 2] - 0.5]),
        )
    ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1", type="directional")
    if table is not None:
        ET.SubElement(
            world,
            "geom",
            name="table",
            type="box",
            **pose(table["T"]),
            size=numbers(np.array(table["size"]) / 2),
            rgba=numbers([*table["rgb"], 1]),
        )
    for i, box in enumerate(boxes):
        name = f"object_{i}"
        body = ET.SubElement(world, "body", name=name, **pose(box["T"]))
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            size=numbers(np.array(box["size"]) / 2),
            density=str(params.density),
            priority="2",
            solref="0.005 1",
            friction=f"{params.friction} 0.005 0.0001",
            rgba=numbers([*box["rgb"], 1]),
        )
    return ET.tostring(root, encoding="unicode")


class Env:
    """Absolute position targets, left then right. Only reset sets configuration directly."""

    def __init__(self, xml, q):
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        expected = [f"{s}_joint{i}" for s in SIDES for i in range(1, 9)]
        if [self.model.joint(i).name for i in range(16)] != expected or [
            self.model.actuator(i).name for i in range(self.model.nu)
        ] != [name for name in expected if not name.endswith("8")]:
            raise ValueError("Station joint/actuator order changed")
        self.initial = state_array(q).copy()
        self.reset()

    def controls(self, q):
        u = state_array(q).copy()
        u[:, 6] *= OPEN
        u = u.ravel()
        lo, hi = self.model.actuator_ctrlrange.T
        if np.any((u < lo - 1e-6) | (u > hi + 1e-6)):
            raise ValueError("Outside station joint range")
        return u

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        u = self.controls(self.initial)
        self.data.ctrl[:] = u
        self.data.qpos[:16] = u.reshape(2, 7)[:, [0, 1, 2, 3, 4, 5, 6, 6]].ravel()
        mj.mj_forward(self.model, self.data)
        return self.observe()

    def observe(self):
        q = self.data.qpos[:16].reshape(2, 8)
        state = q[:, :7].copy()
        state[:, 6] = np.clip(q[:, 6:].mean(axis=1) / OPEN, 0.0, 1.0)
        return dict(
            time_s=self.data.time,
            q=state,
            qvel=self.data.qvel[:16].copy(),
            tcp=self.data.site_xpos.copy(),
            objects=self.data.qpos[16:].reshape(-1, 7).copy(),
            contacts=self.data.ncon,
        )

    def step(self, action, substeps=25):
        if substeps < 1:
            raise ValueError("Expected positive step count")
        self.data.ctrl[:] = self.controls(action)
        mj.mj_step(self.model, self.data, nstep=substeps)
        mj.mj_forward(self.model, self.data)
        return self.observe()

    def camera_pose(self, role):
        return body_pose(self.data, CAM_BODIES[role])
