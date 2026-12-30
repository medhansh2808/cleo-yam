"""Three RGB views at one packing decision. No live object poses in preprocessing."""

import cv2
import mujoco as mj
import numpy as np

SIZE = 96
XY_SCALE = 0.020


def anchors(layout):
    """Nominal training layout, shared across every jittered reset."""
    maroon, orange = layout["bottle_xy_m"][1:3]
    carton = layout["bin_xy_m"]
    return np.array([maroon, carton, orange, carton])


def crop_windows(layout):
    pose = np.asarray(layout["top_pose"])
    top = layout["profiles"]["top"]
    # Project the initial workspace priors once. Keep the cap visible near the image edge.
    xyz = np.column_stack([anchors(layout), [0.285, 0.13, 0.260, 0.13]])
    uv = (xyz - pose[:3, 3]) @ pose[:3, :3] @ np.asarray(top["K"]).T
    centers = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
    windows = []
    for center, size in zip(centers, (96, 240, 96, 240), strict=True):
        x, y = np.clip(center - size // 2, 0, np.array(top["shape"][::-1]) - size)
        windows.append((slice(y, y + size), slice(x, x + size)))
    return windows


def top_crop(image, window):
    return cv2.resize(image[window], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class SkillViews:
    def __init__(self, task):
        self.windows = crop_windows(task.layout)
        self.opts = mj.MjvOption()
        self.opts.geomgroup[3] = 0
        self.opts.sitegroup[:] = 0
        height, width = task.layout["profiles"]["top"]["shape"]
        self.renderer = mj.Renderer(task.env.model, height=height, width=width)

    def capture(self, task):
        frames = []
        for camera in ("top", "left_wrist", "right_wrist"):
            self.renderer.update_scene(task.env.data, camera, scene_option=self.opts)
            image = self.renderer.render()
            if camera == "top":
                frames.append(top_crop(image, self.windows[task.phase]))
            else:
                frames.append(cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        rgb = np.stack(frames).transpose(0, 3, 1, 2).copy()
        q = task.env.observe()["q"].ravel()
        previous = task.pick if task.phase % 2 else np.zeros(4)
        proprio = np.r_[q, previous].astype(np.float32)
        # Separate privileged label for supervision and error reporting only.
        target = task.ids[-1 if task.phase % 2 else 1 + task.phase // 2]
        return rgb, proprio, task.env.data.xpos[target, :2].copy()
