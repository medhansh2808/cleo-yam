"""Run the standalone server over loopback against an isolated simulated YAM."""

import argparse
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch
from openpi_control.inference import BimanualObservation, MolmoActClient, time_scale

from yam_r2s.legacy.serve_student import ROLES, Episode, Student, profile_maps, server_for
from yam_r2s.legacy.skill_views import SkillViews
from yam_r2s.legacy.yambox import KarmaTiming


def run(student, output, speed):
    plant = KarmaTiming(student.layout)
    plant.reset(8 << 110, 0.012)
    views = SkillViews(plant)

    def render():
        frames = []
        for name in ROLES:
            views.renderer.update_scene(plant.env.data, name, scene_option=views.opts)
            frames.append(views.renderer.render().copy())
        return frames

    try:
        reference = SimpleNamespace(
            q=None,
            frames={
                role: [SimpleNamespace(rgb=image)]
                for role, image in zip(ROLES, render(), strict=True)
            },
        )
        maps = {}
        for role in ROLES:
            p = student.layout["profiles"][role]
            k = np.array(p["K"])
            profile = SimpleNamespace(
                width=848,
                height=480,
                fx=k[0, 0],
                fy=k[1, 1],
                ppx=k[0, 2] + 104,
                ppy=k[1, 2],
                coeffs=[0.0] * 5,
            )
            maps[role] = {(480, 848): profile_maps(profile, p)}
        episode = Episode(student, output, reference, maps)
        with server_for(episode, 0) as server, requests.Session() as session:
            session.trust_env = False
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = MolmoActClient(
                    f"http://127.0.0.1:{server.server_port}",
                    session=session,
                    timeout_s=5,
                    jpeg_quality=95,
                    enable_cuda_graph=False,
                )
                client.health()
                for _ in range(150):
                    frames = [
                        np.pad(im, ((0, 0), (104, 104), (0, 0)), mode="edge") for im in render()
                    ]
                    obs = BimanualObservation(*frames, plant.env.observe()["q"].ravel())
                    chunk = client.infer(obs, "pack both bottles")
                    assert chunk.shape == (6, 14)
                    for row in time_scale(chunk, speed):
                        plant._advance(row.reshape(2, 7))
                        plant.steps += 1
                        result = plant.goal.update(plant.env)
                    if episode.plan.phase == 4 and not episode.plan.pending:
                        print(
                            "HTTP rehearsal complete",
                            episode.n,
                            "requests",
                            plant.steps,
                            "ticks",
                            "final placement",
                            result,
                            flush=True,
                        )
                        if not result["success"]:
                            raise RuntimeError("Placement failed")
                        return
                raise RuntimeError("Incomplete trajectory")
            finally:
                server.shutdown()
                thread.join()
    finally:
        views.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, choices=(0.5, 1.0), default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    run(Student(args.checkpoint), args.output, args.speed)
