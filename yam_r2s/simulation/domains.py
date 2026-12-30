"""Seeded object and workcell variation for the privileged packing task."""

import numpy as np

from yam_r2s.simulation.bottles import BIN, PROFILES

# Profiles are stacks of convex solids in mm. Stable body names identify slots,
# independent of the bottle assigned to each slot.
TRAIN = {
    "straight": [(190, 34, 34), (210, 34, 18), (228, 18, 18), (246, 20, 20)],
    "flask": [(35, 41, 41), (95, 41, 34), (188, 34, 34), (207, 34, 23), (225, 23, 23)],
    "thermos": [(209, 36, 36), (219, 36, 32), (253, 32, 32)],
    "sport": [
        (87, 37, 37),
        (118, 37, 31),
        (180, 31, 31),
        (221, 31, 37),
        (236, 37, 22),
        (258, 22, 22),
    ],
}
HELD_OUT = {
    "taper": [(188, 40, 30), (213, 30, 17), (234, 17, 17), (260, 19, 19)],
    "stepped": [
        (60, 36, 36),
        (82, 36, 27),
        (123, 27, 27),
        (135, 27, 38),
        (202, 38, 38),
        (218, 38, 23),
        (240, 23, 23),
    ],
}
DOMAINS = ("fixed", "mixed", "wide", "novel")
EXTRA = 12


def radius(parts):
    return max(max(a, b) for _, a, b, _ in parts) / 1000


def sample(layout, seed, domain, *, spread=False):
    """Build a case from a seed. Reject overlapping and unsupported starts only."""
    if domain not in DOMAINS[1:]:
        raise ValueError("Expected randomized domain")
    rng = np.random.default_rng(seed)
    wide = domain == "wide"
    bank = HELD_OUT if domain == "novel" else TRAIN
    shapes = list(bank)
    if domain != "novel":
        shapes += ["maroon", "orange"]
    profiles = {}
    params = {}
    for slot, (_, _, palette) in PROFILES.items():
        family = str(rng.choice(shapes))
        if family in PROFILES:
            sections = [p[:3] for p in PROFILES[family][1]]
        else:
            sections = bank[family]
        height_scale = rng.uniform(0.92, 1.10)
        width_scale = rng.uniform(0.88, 1.06)
        parts = [
            (z * height_scale, a * width_scale, b * width_scale, int(i == len(sections) - 1))
            for i, (z, a, b) in enumerate(sections)
        ]
        mass = rng.uniform(0.025, 0.120 if wide else 0.075)
        friction = rng.uniform(0.35 if wide else 0.55, 1.15)
        profiles[slot] = (mass, parts, [palette[0], palette[-1]])
        params[slot] = dict(
            family=family,
            height_scale=height_scale,
            width_scale=width_scale,
            mass_kg=mass,
            friction=friction,
        )
    radii = np.array([radius(parts) for _, parts, _ in profiles.values()])
    extent = 0.100 if wide else (0.075 if spread else 0.050)
    degrees = 30 if wide else (22 if spread else 15)
    centers = np.array(layout["bottle_xy_m"])
    for attempt in range(1, 257):
        xy = centers + rng.uniform(-extent, extent, (4, 2))
        box = np.array(layout["bin_xy_m"]) + rng.uniform(-extent, extent, 2)
        yaw = layout["bin_yaw_rad"] + np.deg2rad(rng.uniform(-1, 1) * degrees)
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        # Table bounds in build_xml. Check all corners and all footprint pairs.
        if np.any(abs(box - [0.161, -0.017]) + abs(rot) @ (BIN[:2] / 2) > [0.4, 0.8]):
            continue
        if np.any(abs(xy - [0.161, -0.017]) + radii[:, None] > [0.4, 0.8]):
            continue
        gaps = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) - radii[:, None] - radii[None, :]
        if np.min(gaps + np.eye(4)) < 0.004:
            continue
        edge = np.maximum(abs((xy - box) @ rot) - BIN[:2] / 2, 0)
        if np.any(np.linalg.norm(edge, axis=1) < radii + 0.004):
            continue
        case = dict(
            domain=domain,
            bottles=params,
            xy_m=xy.tolist(),
            carton_xy_m=box.tolist(),
            yaw_rad=float(yaw),
            carton_mass_kg=rng.uniform(0.105, 0.21),
            attempts=attempt,
        )
        return profiles, case
    raise ValueError(f"No valid layout for seed {seed}")


def shape_features(profiles, case, yaw):
    """Geometric and dynamic privileged inputs. No target family ID."""
    values = [np.sin(yaw), np.cos(yaw)]
    for slot in ("maroon", "orange"):
        mass, parts, _ = profiles[slot]
        low = 0
        for high, a, b, _ in parts:
            if high >= 163:
                grip = a + (b - a) * (163 - low) / (high - low)
                break
            low = high
        mu = case["bottles"][slot]["friction"] if case else 0.8
        values.extend(
            [
                (parts[-1][0] - 250) / 50,
                (radius(parts) - 0.035) / 0.01,
                (grip - 35) / 10,
                (mass - 0.05) / 0.04,
                (mu - 0.8) / 0.3,
            ]
        )
    return values
