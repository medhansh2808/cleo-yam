"""Privileged two-bottle teacher task. All trajectories go through MuJoCo actuators."""

import math

import mujoco as mj
import numpy as np

from yam_r2s.simulation.bottles import PROFILES, PairGoal, build_xml
from yam_r2s.simulation.domains import sample, shape_features
from yam_r2s.simulation.station import Env

TARGETS = ("maroon", "orange")
N_PHASES = 4
N_ACTIONS = 4
# Phase, object positions and up vectors, TCP error, jaw openings, last grasp parameters.
N_FEATURES = N_PHASES + 5 * 6 + 2 * 3 + 2 + N_ACTIONS


def horizontal_ik(point):
    """Base-relative YAM v1 IK with a horizontal gripper facing radially outward."""
    x, y, z = point
    # Shoulder, elbow and tcp offsets from the pinned linear_4310 station.
    a, b = 0.264, math.hypot(0.245, 0.060)
    r, h = math.hypot(x, y) - 0.27637, z - 0.1134
    d = math.hypot(r, h)
    if not abs(a - b) < d < a + b:
        raise ValueError("Unreachable waypoint")
    elbow = math.pi - math.atan2(0.060, 0.245) - math.acos((d * d - a * a - b * b) / (2 * a * b))
    shoulder = math.pi - math.atan2(h, r) - math.acos((d * d + a * a - b * b) / (2 * d * a))
    return [math.atan2(y, x), shoulder, elbow, shoulder - elbow, 0, 0]


class Waypoints:
    """Shared IK primitives. The caller handles interpolation and actual execution."""

    def _waypoint(self, i, x, y, z, jaw, steps, hold=4):
        goal = self.q.copy()
        try:
            joints = horizontal_ik(np.array([x, y, z]) - self.bases[i])
        except ValueError as exc:
            raise _Failure("unreachable") from exc
        lo, hi = self.arm_limits(i)
        if (joints < lo).any() or (joints > hi).any():
            raise _Failure("joint_limit")
        goal[i] = [*joints, jaw]
        self._move(goal, steps, hold)

    def approach(self, i, a, x, y):
        # PPO selects depth along approach, lateral error correction, height and grip.
        dx = 0.004 + 0.022 * a[0]
        dy = 0.012 * a[1]
        h = 0.163 + 0.018 * a[2]
        jaw = 0.62 + 0.22 * a[3]
        # A close bottle can put the full 100 mm approach behind the reachable
        # workspace. Shorten the standoff only if IK fails before any motion.
        for distance in (0.100, 0.085, 0.070, 0.055):
            try:
                self._waypoint(i, x - distance, y, 0.17, 1, 26)
                break
            except _Failure as exc:
                if str(exc) not in ("joint_limit", "unreachable") or distance == 0.055:
                    raise
        self._waypoint(i, x + dx, y + dy, h, 1, 14)
        self._waypoint(i, x + dx, y + dy, h, jaw, 5)
        return dx, dy, h, jaw

    def carry(self, i, a, center, rotation):
        x, y = center + rotation @ [0.105 * a[0], 0.067 * a[1]]
        h = 0.163 + 0.018 * self.pick[2]
        jaw = self.q[i, 6]
        release = h + 0.023 + 0.021 * a[2]
        self._waypoint(i, x, y, h + 0.20, jaw, round(30 + 10 * a[3]))
        return x, y, h, jaw, release

    def release(self, i, x, y, h, jaw, release, initial):
        self._waypoint(i, x, y, release, jaw, 20)
        self._waypoint(i, x, y, release, 1, 6)
        self._waypoint(i, x - 0.10, y + (0.075 if i == 0 else -0.075), h + 0.10, 1, 13)
        home = self.q.copy()
        home[i] = initial[i]
        self._move(home, 30)


class Packing(Waypoints):
    """Two sequential pick/transfer decisions per arm, one complete episode per reset."""

    def __init__(self, layout, domain="fixed", conditioned=False):
        self.layout = layout
        self.domain = domain
        self.conditioned = conditioned
        self.case = None
        yaw = layout["bin_yaw_rad"]
        self.nominal_carton_rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        )
        self.env = Env(build_xml(layout), layout["q"])
        m = self.env.model
        self.bases = np.asarray(layout["base_xyz_m"])
        self.names = [*PROFILES, "carton"]
        self.ids = [m.body(name).id for name in self.names]
        self.nominal = m.qpos0[16:].reshape(5, 7)[:, :3].copy()
        self.limits = m.actuator_ctrlrange[:6].T
        self.tips = [
            [m.body(f"{side}_tip_{finger}").id for finger in ("left", "right")]
            for side in ("left", "right")
        ]

    def _sample(self, seed):
        return sample(self.layout, seed, self.domain)

    def _jitter(self, seed, jitter):
        self.start[:, :2] += np.random.default_rng(seed).uniform(-jitter, jitter, (5, 2))

    def reset(self, seed, jitter, record=False):
        """Jitter XY only at reset. Keep the estimated joint and jaw state."""
        if not 0 <= jitter <= 0.020:
            raise ValueError("Expected jitter in [0, 0.020] metres")
        if self.domain != "fixed":
            # Only reject penetrations at reset. Retain all execution failures.
            for retry in range(12):
                trial_seed = seed if retry == 0 else [seed, retry]
                profiles, self.case = self._sample(trial_seed)
                self.case["reset_retries"] = retry
                spec = dict(
                    self.layout,
                    bottle_xy_m=self.case["xy_m"],
                    bin_xy_m=self.case["carton_xy_m"],
                    bin_yaw_rad=self.case["yaw_rad"],
                )
                self.env = Env(build_xml(spec, profiles, self.case), spec["q"])
                if not self.env.data.ncon:
                    break
            else:
                raise ValueError(f"Repeated invalid starts at {seed}")
            self.env.profiles = profiles
            self.start = self.env.model.qpos0[16:].reshape(5, 7)[:, :3].copy()
            self.ids = [self.env.model.body(n).id for n in self.names]
        else:
            self.env.reset()
            self.start = self.nominal.copy()
            self._jitter(seed, jitter)
        m, d = self.env.model, self.env.data
        d.qpos[16:].reshape(5, 7)[:, :3] = self.start
        mj.mj_forward(m, d)
        if d.ncon:
            raise ValueError(f"Initial penetration at seed {seed}")
        self.phase = 0
        self.pick = np.zeros(4)
        self.lifted = [False, False]
        self.goal = PairGoal(TARGETS)
        self.q = self.env.initial.copy()
        self.steps = 0
        self.done = False
        self.trace = [] if record else None
        self.last = self.goal.update(self.env)
        return self.features()

    def features(self):
        d = self.env.data
        xyz = d.xpos[self.ids]
        delta = (xyz - self.nominal) / [0.08, 0.08, 0.20]
        up = d.xmat[self.ids, 2::3]
        rel = (xyz[1:3] + [0, 0, 0.16] - d.site_xpos) / 0.25
        values = np.concatenate(
            [
                np.eye(N_PHASES)[self.phase],
                delta.ravel(),
                up.ravel(),
                rel.ravel(),
                self.env.observe()["q"][:, 6],
                self.pick,
            ]
        )
        if self.conditioned:
            yaw = math.atan2(d.xmat[self.ids[-1], 3], d.xmat[self.ids[-1], 0])
            values = np.r_[
                values, shape_features(getattr(self.env, "profiles", PROFILES), self.case, yaw)
            ]
        return np.clip(values, -3, 3).astype(np.float32)

    def arm_limits(self, i):
        return self.limits

    def _advance(self, q):
        self.env.step(q)

    def _move(self, goal, steps, hold=4):
        # Interpolate at the same 20 Hz as demonstrations. Never write qpos after reset.
        start = self.q
        for i in range(1, steps + hold + 1):
            t = min(1.0, i / steps)
            q = start + (goal - start) * (t * t * (3 - 2 * t))
            self._advance(q)
            self.steps += 1
            if self.trace is not None:
                self.trace.append(q.copy())
            d = self.env.data
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise FloatingPointError("MuJoCo instability during packing")
            if np.min(d.qpos[18::7]) < -0.04:
                raise _Failure("fell_off_table")
            # Sample throughout retreat and settling. Earlier phases cannot finish the pair.
            if self.phase == 3:
                self.last = self.goal.update(self.env)
        self.q = goal

    def _pinched(self, i):
        m, d = self.env.model, self.env.data
        target = self.ids[i + 1]
        touching = set()
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if c.efc_address >= 0 and target in (a, b):
                touching.add(b if a == target else a)
        return set(self.tips[i]) <= touching

    def _grasp(self, i, a, xy=None):
        self.pick = a.copy()
        x, y = self.env.data.xpos[self.ids[i + 1], :2] if xy is None else xy
        dx, dy, h, jaw = self.approach(i, a, x, y)
        closed = self._pinched(i)
        self._waypoint(i, x + dx, y + dy, h + 0.20, jaw, 20)
        body = self.env.data.body(TARGETS[i])
        height = float(body.xpos[2])
        self.lifted[i] = bool(closed and self._pinched(i) and height > 0.135)
        return 0.25 * closed + float(self.lifted[i]) * (1.0 + 0.5 * max(0.0, body.xmat[8]))

    def _transfer(self, i, a, xy=None):
        # Predict a destination in the moving carton's coordinate frame.
        # No assigned slots. Overlapping choices can knock a previous placement out.
        carton = self.env.data.body("carton")
        center, rotation = (
            (carton.xpos[:2], carton.xmat.reshape(3, 3)[:2, :2])
            if xy is None
            else (xy, self.nominal_carton_rotation)
        )
        destination = self.carry(i, a, center, rotation)
        carried = self._pinched(i) and self.lifted[i]
        self.release(i, *destination, self.env.initial)
        if self.phase != 3:
            self.last = self.goal.update(self.env)
        placed = TARGETS[i] in self.last["placed"] and self.lifted[i]
        # Reward room for the other bottle using the measured pose after withdrawal.
        # Slot proximity is shaping only. PairGoal is independent of these hints.
        actual = carton.xmat.reshape(3, 3).T @ (self.env.data.body(TARGETS[i]).xpos - carton.xpos)
        slot = np.array([0.055 if i == 0 else -0.055, 0])
        precision = max(0.0, 1.0 - np.linalg.norm(actual[:2] - slot) / 0.085)
        return 0.5 * carried + placed * (2.0 + 2.0 * precision)

    def step(self, action, *, observed_xy=None):
        if self.done:
            raise RuntimeError("Reset after episode end")
        a = np.asarray(action, dtype=float)
        if a.shape != (N_ACTIONS,) or not np.isfinite(a).all() or np.any(abs(a) > 1):
            raise ValueError("Expected four bounded policy outputs")
        i = self.phase // 2
        failure = None
        try:
            reward = (
                self._transfer(i, a, observed_xy)
                if self.phase % 2
                else self._grasp(i, a, observed_xy)
            )
        except _Failure as exc:
            failure = str(exc)
            reward = -1.0
        self.phase += 1
        self.done = bool(failure or self.phase == N_PHASES)
        if not self.done:
            return self.features(), float(reward), None
        d = self.env.data
        # Protect the two distractors, including from a successful but destructive sweep.
        others = [0, 3]
        ids = [self.ids[j] for j in others]
        moved = np.linalg.norm(d.xpos[ids] - self.start[others], axis=1)
        disturbed = bool((moved > 0.05).any() or (d.xmat[ids, 8] < 0.95).any())
        success = bool(not failure and self.last["success"] and all(self.lifted) and not disturbed)
        reason = failure or (
            "disturbed"
            if disturbed
            else "missed_lift"
            if not all(self.lifted)
            else "success"
            if success
            else "missed_placement"
        )
        info = dict(
            success=success,
            reason=reason,
            lifted=self.lifted,
            steps=self.steps,
            placed=self.last["placed"] if not failure else [],
            disturbed=disturbed,
        )
        if self.case:
            info["case"] = self.case
        return None, float(reward + 4.0 * success - disturbed), info


class _Failure(Exception):
    """Valid terminal task failure. Numerical instability instead aborts training."""
