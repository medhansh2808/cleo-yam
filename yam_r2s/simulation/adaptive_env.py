"""Closed-loop packing at 5 Hz with 20 Hz joint targets and MuJoCo contact dynamics."""

import math

import mujoco as mj
import numpy as np

from yam_r2s.simulation.bottles import BIN, PROFILES, PairGoal
from yam_r2s.simulation.domains import radius, sample
from yam_r2s.simulation.packing import TARGETS, Packing, _Failure, horizontal_ik

STAGES = ("approach", "reach", "close", "lift", "carry", "lower", "open", "retreat", "home")
DURATION = (26, 14, 5, 20, 30, 20, 6, 13, 30)
LAB = {"lab_easy": 0.005, "lab": 0.020, "lab_wide": 0.030}
HEIGHTS = (0.250, 0.244)
DOMAINS = (
    *LAB,
    "single",
    "fixed",
    "mixed",
    "spread",
    "clutter",
    "recovery",
    "wide",
    "novel",
    "camera",
    "joints",
    "dynamics",
)
ACTIONS = 7  # xyz, wrist yaw, jaw, speed, retry
PROPRIO = 14 + 16 + 2 + len(STAGES) + 2 + ACTIONS
OBJECT = 3 + 3 + 3 + 3 + 2 + 1
CONTEXT = 2 + 3 + 3 + 1  # carton heading, TCP velocity, target spin and pinch
STATE = PROPRIO + 5 * OBJECT + CONTEXT
PRIVILEGED = STATE + 9
# Workspace coordinates of both targets and carton, then carton yaw in radians.
CENTER = np.array([0.40, 0, 0.40, 0, 0.40, 0, 0])
SCALE = np.array([0.20, 0.45, 0.20, 0.45, 0.20, 0.20, 0.60])


def wrist_ik(point, yaw):
    """Rotate the final horizontal link around joint 5, correcting the wrist centre."""
    x, y, z = point
    angle = math.atan2(y, x) + yaw
    link = 0.18237
    wx, wy = x - link * math.cos(angle), y - link * math.sin(angle)
    base = math.atan2(wy, wx)
    r = math.hypot(wx, wy) + link
    joints = horizontal_ik([r * math.cos(base), r * math.sin(base), z])
    joints[4] = math.atan2(math.sin(base - angle), math.cos(base - angle))
    return np.asarray(joints)


def move_obstacles(case, profiles, rng):
    """Change the two distractors without moving either target or the carton."""
    xy = np.array(case["xy_m"])
    radii = np.array([radius(p[1]) for p in profiles.values()])
    c, s = np.cos(case["yaw_rad"]), np.sin(case["yaw_rad"])
    for j, k, sign in ((0, 1, 1), (3, 2, -1)):
        for _ in range(64):
            candidate = xy[k] + [rng.uniform(-0.16, -0.065), sign * rng.uniform(0.045, 0.115)]
            if np.any(abs(candidate - [0.161, -0.017]) + radii[j] > [0.4, 0.8]):
                continue
            delta = (candidate - case["carton_xy_m"]) @ [[c, -s], [s, c]]
            if np.linalg.norm(np.maximum(abs(delta) - BIN[:2] / 2, 0)) < radii[j] + 0.004:
                continue
            gaps = np.linalg.norm(xy - candidate, axis=1) - radii - radii[j]
            if np.min(np.delete(gaps, j)) >= 0.004:
                xy[j] = candidate
                break
    case["xy_m"] = xy.tolist()


class AdaptivePacking(Packing):
    def _jitter(self, seed, jitter):
        if self.scenario not in LAB:
            return super()._jitter(seed, jitter)
        span = LAB[self.scenario]
        self.start[:4, :2] += np.random.default_rng(seed).uniform(-span, span, (4, 2))

    def _sample(self, seed):
        domain = self.scenario
        bank = domain if domain in ("novel", "wide") else "mixed"
        profiles, case = sample(self.layout, seed, bank, spread=domain in ("spread", "recovery"))
        if domain == "clutter":
            move_obstacles(case, profiles, np.random.default_rng(seed))
        if domain == "dynamics":
            for name, (_, parts, colors) in profiles.items():
                mass = self.rng.uniform(0.08, 0.12)
                case["bottles"][name].update(mass_kg=mass, friction=self.rng.uniform(0.35, 0.55))
                profiles[name] = (mass, parts, colors)
        if self.textures:
            case["texture_seed"] = self.episode_seed
        case["domain"] = domain
        return profiles, case

    def begin(self, seed, domain, *, textures=False):
        if domain not in DOMAINS:
            raise ValueError(domain)
        self.episode_seed = seed
        self.textures = textures
        self.scenario = domain
        self.rng = np.random.default_rng([seed, 47])
        # A randomized reset replaces the model. Restore the original for fixed episodes.
        if domain in ("fixed", "single") or domain in LAB:
            if self.domain != "fixed":
                super().__init__(self.layout)
            for attempt in range(12):
                try:
                    super().reset(seed if not attempt else [seed, attempt], 0.012)
                    break
                except ValueError as exc:
                    if (
                        domain not in LAB
                        or not str(exc).startswith("Initial penetration")
                        or attempt == 11
                    ):
                        raise
        else:
            self.domain = domain
            super().reset(seed, 0.012)
        d = self.env.data
        if domain in ("spread", "joints", "recovery"):
            initial = self.q.copy()
            for _ in range(10):
                q = initial.copy()
                q[:, :6] += self.rng.uniform(-0.055, 0.055, (2, 6))
                q[:, :6] = q[:, :6].clip(*self.limits)
                self.env.initial = q
                self.env.reset()
                if not d.ncon:
                    break
            else:
                self.env.initial = initial
                self.env.reset()
            self.q = self.env.initial.copy()
        self.height = HEIGHTS if domain in LAB else (0.163, 0.163)
        self.arm = 0
        if domain == "single":
            self.arm = seed % 2
            # Move inactive objects to the edge of the table for the warm-up only.
            other = [0, 2 - self.arm, 3]
            self.start[other, :2] = [[0.12, 0.65], [0.36, 0.65], [0.12, -0.65]]
            d.qpos[16:].reshape(5, 7)[:, :3] = self.start
            mj.mj_forward(self.env.model, d)
            if d.ncon:
                raise ValueError("Invalid single-arm start")
        self.goal = PairGoal(TARGETS)
        self.profiles = getattr(self.env, "profiles", PROFILES)
        self.dims = np.array(
            [[p[-1][0] / 250, radius(p) / 0.04] for _, p, _ in self.profiles.values()]
            + [[BIN[2] / 0.25, BIN[0] / 0.08]]
        )
        self.retried = [False, False]
        self.impulse = self.rng.choice([-1.0, 1.0]) if domain == "recovery" else 0.0
        self.pushed = [False, False]
        self.robot_ids = set(range(1, min(self.ids))) - {self.env.model.body("top_camera").id}
        self.cost = 0.0
        self.min_clearance = 1.0
        self.stage = 0
        self.progress = 0.0
        self.previous = np.zeros(ACTIONS)
        self.filtered = np.zeros(5)
        self.last = self.goal.update(self.env)
        self.decisions = 0
        self.release_speed = []
        self.settle_speed = []
        self.contact_force = 0.0

    def observe_policy(self):
        """Only 'proprio' and separately rendered RGB are visible to the student actor."""
        m, d = self.env.model, self.env.data
        obs = self.env.observe()
        i = self.arm
        proprio = np.r_[
            obs["q"].ravel(),
            obs["qvel"] * 0.2,
            np.eye(2)[i],
            np.eye(len(STAGES))[self.stage],
            self.progress / DURATION[self.stage],
            float(self.retried[i]),
            self.previous,
        ]
        idx = self.ids
        xyz = d.xpos[idx]
        # Target, other target, both distractors and carton. All positions are relative.
        order = [1 + i, 2 - i, 0, 3, 4]
        vel = np.array([d.joint(n).qvel[:3] for n in self.names])
        objects = np.column_stack(
            (
                (xyz - d.site_xpos[i]) / 0.4,
                (xyz - xyz[1 + i]) / 0.4,
                d.xmat[idx, 2::3],
                vel,
                self.dims,
                [1, 0, 0, 1, 0],
            )
        )
        yaw = math.atan2(d.xmat[idx[-1], 3], d.xmat[idx[-1], 0])
        twist = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, i, twist, 0)
        pinch = self._pinched(i)
        context = np.r_[
            math.sin(yaw), math.cos(yaw), twist[3:], d.joint(TARGETS[i]).qvel[3:] * 0.1, pinch
        ]
        state = np.r_[proprio, objects[order].ravel(), context]
        mu = [m.geom_friction[m.body_geomadr[k], 0] if m.body_geomnum[k] else 0 for k in idx[:4]]
        critic = np.r_[state, m.body_mass[idx] * 10, mu]
        pose = (np.r_[xyz[1:3, :2].ravel(), xyz[4, :2], yaw] - CENTER) / SCALE
        aux = np.r_[vel[i + 1], pinch]
        if self.layout.get("pack05"):
            offsets = (xyz[1:3, :2] - d.site_xpos[:2, :2]) / 0.3
            aux = np.r_[aux, offsets.ravel().clip(-1, 1)]
        return {
            k: np.asarray(v, dtype=np.float32)
            for k, v in dict(
                proprio=proprio, state=state, critic=critic, pose=pose, aux=aux
            ).items()
        }

    def _command(self, a, pose):
        """Use only the commanded pose, action history and robot controller state."""
        i = self.arm
        name = STAGES[self.stage]
        target = pose[2 * i : 2 * i + 2]
        center = pose[4:6]
        c, s = np.cos(pose[6]), np.sin(pose[6])
        slot = center + (0.055 if i == 0 else -0.055) * np.array([c, s])
        dx, dy, dz, turn, jaw = a
        yaw = 0.0
        opening = 1.0
        if name == "home":
            return self.env.initial[i].copy()
        if name == "approach":
            xy = target + [-0.10 + 0.052 * dx, 0.075 * dy]
            z = self.height[i] + 0.007 + (0.025 if self.scenario in LAB else 0.10) * dz
            yaw = 0.32 * turn
        elif name == "reach":
            xy = target + [0.0106 + 0.019 * dx, 0.016 * dy]
            z = self.height[i] + (0.006 if self.scenario in LAB else 0.022) * dz
            yaw = 0.24 * turn
            self.grasp = (xy, z, yaw)
        elif name == "close":
            xy, z, yaw = self.grasp
            opening = (0.27, 0.38)[i] + 0.08 * jaw if self.scenario in LAB else 0.62 + 0.21 * jaw
            self.grip = opening
        elif name in ("lift", "carry", "lower"):
            start, h, angle = self.grasp
            if name == "lift":
                xy = start + 0.009 * a[:2]
                yaw = angle + 0.04 * turn
            else:
                xy = slot + [0.031 * dx, 0.031 * dy]
                yaw = 0.18 * turn
            z = h + (0.0125 + 0.012 * dz if name == "lower" else 0.20 + 0.035 * dz)
            if self.scenario in LAB and name != "lower":
                z = h + 0.165 + 0.015 * dz
            opening = np.clip(self.grip + 0.035 * jaw, 0.25, 0.95)
            self.drop = (xy, z, yaw)
        elif name == "open":
            xy, z, yaw = self.drop
        else:
            xy, z, yaw = self.drop
            xy = xy + [-0.10 + 0.05 * dx, (0.075 if i == 0 else -0.075) + 0.05 * dy]
            z += 0.0875 + 0.05 * dz
            yaw += 0.15 * turn
        # Shorten the approach only for IK failures. No object pose is read here.
        for adjust in [0.0, 0.015, 0.03, 0.045] if name == "approach" else [0.0]:
            try:
                joints = wrist_ik(np.array([xy[0] + adjust, xy[1], z]) - self.bases[i], yaw)
            except ValueError:
                continue
            if np.all((joints >= self.limits[0]) & (joints <= self.limits[1])):
                return np.r_[joints, opening]
        raise _Failure("unreachable")

    def _penalty(self):
        m, d = self.env.model, self.env.data
        ids = [self.ids[0], self.ids[3]]
        moved = np.linalg.norm(d.xpos[ids] - self.start[[0, 3]], axis=1)
        damage = float(np.maximum(moved / 0.05, (1.0 - d.xmat[ids, 8]) / 0.05).clip(0, 1).sum())
        new = max(self.cost, damage)
        penalty = 2.0 * (new - self.cost)
        self.cost = new
        tcp = d.site_xpos[self.arm]
        gap = np.min(
            np.linalg.norm(d.xpos[ids, :2] - tcp[:2], axis=1) - self.dims[[0, 3], 1] * 0.04
        )
        if tcp[2] < 0.30 and not self.layout.get("pack05"):
            self.min_clearance = min(self.min_clearance, float(gap))
            penalty += 0.012 * max(0.0, 1.0 - gap / 0.06)
        force = np.zeros(6)
        for j, contact in enumerate(d.contact):
            a, b = m.geom_bodyid[contact.geom]
            if contact.efc_address < 0 or a not in self.robot_ids and b not in self.robot_ids:
                continue
            mj.mj_contactForce(m, d, j, force)
            self.contact_force = max(self.contact_force, float(force[0]))
            penalty += 0.002 * min(5.0, max(0.0, force[0] / 30.0 - 1.0))
        return penalty

    def _distance(self):
        d = self.env.data
        point = d.xpos[self.ids[1 + self.arm]] + [0, 0, self.height[self.arm]]
        return np.linalg.norm(point - d.site_xpos[self.arm])

    def _advance(self, retry):
        name = STAGES[self.stage]
        i = self.arm
        d = self.env.data
        reward = 0.0
        following = self.stage + 1
        if name == "close":
            self.closed = self._pinched(i)
            reward += 0.4 * self.closed
            if retry and not self.retried[i]:
                self.retried[i] = True
                following = 0
                reward -= 0.5
        if name == "lift":
            self.lifted[i] = bool(
                self.closed and self._pinched(i) and d.xpos[self.ids[i + 1], 2] > 0.135
            )
            reward += 2.0 * self.lifted[i] - 0.8
        if name == "carry":
            reward += float(self.lifted[i] and self._pinched(i))
        if name == "lower":
            speed = float(np.linalg.norm(d.joint(TARGETS[i]).qvel[:3]))
            self.release_speed.append(speed)
            reward += float(self._pinched(i)) * max(0.0, 1.0 - speed / 0.10)
        if name == "home":
            placed = TARGETS[i] in self.last["placed"] and self.lifted[i]
            reward += 3.0 * placed
            velocity = d.joint(TARGETS[i]).qvel
            self.settle_speed.append(float(np.linalg.norm(velocity[:3])))
            if placed:
                # Dense credit for quiet individual placements before the pair bonus.
                reward += 0.5 * math.exp(
                    -self.settle_speed[-1] / 0.02 - np.linalg.norm(velocity[3:]) / 0.2
                )
            if i == 1 or self.scenario == "single":
                self.done = True
                return reward
            self.arm = 1
            following = 0
        self.stage = following
        self.progress = 0.0
        self.filtered.fill(0.0)
        return reward

    def step_policy(self, action, prediction, *, on_tick=None):
        if self.done:
            raise RuntimeError("Reset required")
        a = np.asarray(action, float)
        pose = np.asarray(prediction, float)
        if (
            a.shape != (ACTIONS,)
            or pose.shape != (7,)
            or not np.isfinite(np.r_[a, pose]).all()
            or np.max(abs(a)) > 1
        ):
            raise ValueError("Bad policy command")
        pose = pose * SCALE + CENTER
        i = self.arm
        before = self._distance()
        reward = -0.002 * float(np.square(a - self.previous).sum()) - 0.003
        self.previous = a.copy()
        self.decisions += 1
        failure = None
        self.filtered += (0.55 if self.progress else 1.0) * (a[:5] - self.filtered)
        try:
            duration = DURATION[self.stage]
            # Keep the commanded joint position steady during the settling ticks.
            endpoint = (
                self._command(self.filtered, pose) if self.progress < duration else self.q[i].copy()
            )
            for _ in range(4):
                # Interpolate the remaining part of the smoothstep to the latest endpoint.
                # Four settling ticks at each waypoint reproduce the 20 Hz base controller.
                t = min(1.0, self.progress / duration)
                self.progress += 1.0 + 0.22 * a[5] if t < 1 else 1.0
                u = min(1.0, self.progress / duration)
                blend = (
                    1.0 if u >= 1 else 1.0 - ((1 - u) / (1 - t)) ** 2 * (1 + 2 * u) / (1 + 2 * t)
                )
                self.q[i] += blend * (endpoint - self.q[i])
                d = self.env.data
                if self.impulse and self.stage == 0 and u >= 0.45 and not self.pushed[i]:
                    d.xfrc_applied[self.ids[i + 1], 1] = 0.65 * self.impulse
                    self.pushed[i] = True
                self.env.step(self.q)
                if on_tick is not None:
                    on_tick(self.env)
                d.xfrc_applied[:] = 0
                self.steps += 1
                if d.warning.number.any() or not np.isfinite(d.qpos).all():
                    raise FloatingPointError("Unstable MuJoCo state")
                if np.min(d.qpos[18::7]) < -0.04:
                    raise _Failure("fell_off_table")
                reward -= self._penalty()
                if self.stage >= 6:
                    self.last = self.goal.update(self.env)
                if self.progress >= duration + 4 - 1e-7:
                    break
            if self.stage < 2:
                reward += 2.0 * (before - self._distance())
            if self.stage in (3, 4, 5):
                reward += 0.012 * self._pinched(i) * max(0.0, d.xmat[self.ids[i + 1], 8])
            if self.progress >= duration + 4 - 1e-7:
                reward += self._advance(a[6] > 0.5)
        except _Failure as exc:
            failure = str(exc)
            self.done = True
        if not self.done:
            return float(reward), None
        ids = [self.ids[0], self.ids[3]]
        d = self.env.data
        disturbed = bool(
            (np.linalg.norm(d.xpos[ids] - self.start[[0, 3]], axis=1) > 0.05).any()
            or (d.xmat[ids, 8] < 0.95).any()
        )
        single = self.scenario == "single"
        lifted = self.lifted[i] if single else all(self.lifted)
        goal = TARGETS[i] in self.last["placed"] if single else self.last["success"]
        success = bool(not failure and lifted and goal and not disturbed)
        reason = failure or (
            "disturbed"
            if disturbed
            else "missed_lift"
            if not lifted
            else "success"
            if success
            else "missed_placement"
        )
        info = dict(
            seed=self.episode_seed,
            domain=self.scenario,
            success=success,
            reason=reason,
            placed=self.last["placed"],
            lifted=self.lifted,
            disturbed=disturbed,
            steps=self.steps,
            decisions=self.decisions,
            retried=self.retried,
            min_clearance_m=self.min_clearance,
            release_speed=self.release_speed,
            settle_speed=self.settle_speed,
            pushed=self.pushed,
            peak_force=self.contact_force,
        )
        return float(reward + 6.0 * success - 2.0 * disturbed - 2.0 * bool(failure)), info
