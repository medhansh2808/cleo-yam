"""Model-bound RGB renderers and CPU-only simulation worker for adaptive packing."""

import traceback

import cv2
import mujoco as mj
import numpy as np

from yam_r2s.simulation.adaptive_env import AdaptivePacking

HEIGHT, WIDTH = 240, 320


def randomize(env, rng, strength):
    m = env.model
    for j in range(m.ncam):
        m.cam_pos[j] += rng.uniform(-0.003, 0.003, 3) * strength
        dq = np.empty(4)
        mj.mju_euler2Quat(dq, rng.uniform(-0.007, 0.007, 3) * strength, "xyz")
        mj.mju_mulQuat(m.cam_quat[j], m.cam_quat[j].copy(), dq)
        m.cam_intrinsic[j, :2] *= 1.0 + rng.uniform(-0.012, 0.012) * strength
        m.cam_intrinsic[j, 2:] += rng.uniform(-1, 1, 2) * strength
    m.light_dir[0] = [*rng.uniform(-0.5, 0.5, 2), -1.0]
    m.light_diffuse[0] = rng.uniform(0.22, 0.50, 3)
    m.vis.headlight.ambient[:] = rng.uniform(0.39, 0.57)
    m.geom("table").rgba[:3] = rng.uniform(0.42, 0.82, 3)
    # Preserve the colour identity of each bottle, varying label and cap appearance.
    for name in env.profiles:
        rows = m.geom_bodyid == m.body(name).id
        m.geom_rgba[rows, :3] = np.clip(
            m.geom_rgba[rows, :3] * rng.uniform(0.83, 1.17, (rows.sum(), 3)), 0, 1
        )
    # Sample sky colour separately from the table and bottle materials.
    j = int(np.flatnonzero(m.tex_type == mj.mjtTexture.mjTEXTURE_SKYBOX)[0])
    size = m.tex_width[j] * m.tex_height[j] * m.tex_nchannel[j]
    sky = m.tex_data[m.tex_adr[j] : m.tex_adr[j] + size].reshape(-1, 3)
    sky[:] = (rng.uniform(70, 155, 3) + rng.normal(0, 6, sky.shape)).clip(0, 255)
    mj.mj_forward(m, env.data)


class Views:
    def __init__(self, task, augment):
        self.rng = np.random.default_rng([task.episode_seed, 71])
        self.augment = augment
        if augment:
            randomize(task.env, self.rng, 2 if task.scenario == "camera" else 1)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.sitegroup[:] = 0
        # The station default is a 4096² shadow map per camera, far larger
        # than these sensor frames. Vary cast shadows during augmentation.
        task.env.model.vis.quality.shadowsize = 512
        self.renderer = mj.Renderer(task.env.model, height=HEIGHT, width=WIDTH)
        if augment:
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.rng.random() < 0.7
        self.gains = self.rng.uniform(0.82, 1.17, 3)
        self.grain = self.rng.normal(0, 6, (HEIGHT, WIDTH)).astype(np.int16)

    def capture(self, task):
        # Pack the three full fields of view into one contiguous uint8 tensor.
        packed = np.empty((HEIGHT + HEIGHT // 2, WIDTH, 3), np.uint8)
        for i, name in enumerate(("top", "left_wrist", "right_wrist")):
            self.renderer.update_scene(task.env.data, name, scene_option=self.options)
            frame = self.renderer.render()
            if self.augment:
                rng = self.rng
                if rng.random() < 0.12:
                    frame = cv2.blur(frame, (5, 1))
                if rng.random() < 0.08:
                    y, x = rng.integers([0, 0], [HEIGHT - 22, WIDTH - 28])
                    frame[y : y + 22, x : x + 28] = 100
                # Subtle texture on smooth surfaces plus temporally varying sensor noise.
                noise = rng.normal(0, 2, (HEIGHT, WIDTH)).astype(np.int16)
                frame = (
                    (
                        cv2.convertScaleAbs(frame, alpha=self.gains[i]).astype(np.int16)
                        + (self.grain + noise)[:, :, None]
                    )
                    .clip(0, 255)
                    .astype(np.uint8)
                )
                if i and rng.random() < 0.035:
                    frame.fill(0)
            if i == 0:
                packed[:HEIGHT] = frame
            else:
                x = (i - 1) * WIDTH // 2
                packed[HEIGHT:, x : x + WIDTH // 2] = cv2.resize(
                    frame, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA
                )
        return packed


def worker(conn, layout, domain, conditioned):
    cv2.setNumThreads(1)
    if layout.get("pack05"):
        from yam_r2s.simulation.pack05_views import Pair, PhotoViews

        task = Pair(layout)
    else:
        task = AdaptivePacking(layout)
    views = None

    def observe():
        obs = task.observe_policy()
        if views is not None:
            obs["rgb"] = views.capture(task)
        return obs

    try:
        while True:
            request = conn.recv()
            if request is None:
                break
            op, data = request
            if op == "reset":
                if views is not None:
                    views.renderer.close()
                    views = None
                seed, scenario, vision, augment = data
                task.begin(seed, scenario, textures=vision and augment)
                if vision:
                    views = (
                        PhotoViews(task, augment)
                        if layout.get("pack05")
                        else Views(task, augment and task.case is not None)
                    )
                result = observe()
            elif op == "step":
                reward, info = task.step_policy(*data)
                result = (None if info else observe(), reward, info)
            else:
                raise ValueError(op)
            conn.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if views is not None:
            views.renderer.close()
        conn.close()
