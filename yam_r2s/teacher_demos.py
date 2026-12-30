"""Render verified Pack04 teacher test traces at the native 20 Hz control rate."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mujoco as mj

from yam_r2s.simulation.adaptive_env import STAGES, AdaptivePacking


def replay(task, trial, output):
    task.begin(trial["seed"], "lab")
    model = task.env.model
    model.vis.quality.shadowsize = 512
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.26, 0, 0.16]
    camera.distance, camera.azimuth, camera.elevation = 1.42, 150, -39
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "demo.mp4"
        with mj.Renderer(model, height=480, width=640) as renderer:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
            if not writer.isOpened():
                raise OSError("Cannot create MP4")

            def draw(env):
                renderer.update_scene(env.data, camera, scene_option=options)
                writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))

            try:
                result = None
                for phase, *action in trial["actions"]:
                    if task.done or phase != task.arm * len(STAGES) + task.stage:
                        raise RuntimeError("Replay diverged from teacher phase")
                    _, result = task.step_policy(
                        action, task.observe_policy()["pose"], on_tick=draw
                    )
            finally:
                writer.release()
        if not result or not result["success"] or result["steps"] != trial["steps"]:
            raise RuntimeError("Replay did not reproduce successful placement")
        check = cv2.VideoCapture(str(path))
        try:
            if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != result["steps"] or not check.read()[0]:
                raise OSError("Incomplete MP4")
        finally:
            check.release()
        path.replace(output)
        print(output, "seed", trial["seed"], result["placed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())
    if cfg["role"] != "teacher" or not cfg.get("pack04") or args.count < 1:
        parser.error("Expected Pack04 teacher and positive count")
    report = json.loads((args.run / "test.json").read_text())
    trials = [t for t in report["results"]["lab"]["trials"] if t["success"]]
    if not trials:
        raise SystemExit("No successful lab trials to render")
    folder = args.run / "demos"
    folder.mkdir(exist_ok=True)
    task = AdaptivePacking(cfg["layout"])
    for index, trial in enumerate(trials[: args.count], 1):
        replay(task, trial, folder / f"success-{index:02d}.mp4")


if __name__ == "__main__":
    main()
