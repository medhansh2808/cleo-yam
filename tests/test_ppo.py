import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_gae():
    from yam_r2s.training.ppo import advantages

    np.testing.assert_allclose(advantages([0, 1], [0.3, 0.2], 0.9, 1.0), [0.6, 0.8])
    np.testing.assert_allclose(advantages([1], [0.8]), [0.2])


def test_cpu_train_resume_eval(tmp_path):
    run = tmp_path / "test"
    report = tmp_path / "eval.json"

    def cli(*args):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "yam_r2s.legacy.train",
                "--workers",
                "2",
                "--device",
                "cpu",
                *args,
            ],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            timeout=180,
        )

    cli("--run", run, "--batch", "3", "--eval-episodes", "1", "--updates", "1")

    def load():
        return torch.load(run / "latest.pt", map_location="cpu", weights_only=True)

    one = load()
    assert one["update"] == 1
    assert torch.count_nonzero(one["model"]["actor.4.weight"]) > 0
    cli("--resume", run, "--updates", "2")
    two = load()
    assert two["update"] == 2 and two["config"]["batch"] == 3
    assert not torch.equal(one["model"]["actor.4.weight"], two["model"]["actor.4.weight"])
    assert two["optimizer"]["state"][0]["step"] > one["optimizer"]["state"][0]["step"]
    cli("--evaluate", run / "best.pt", "--episodes", "2", "--report", report)
    evaluation = json.loads(report.read_text())
    assert evaluation["summary"]["episodes"] == 2
    assert sum(evaluation["summary"]["outcomes"].values()) == 2
    best = json.loads((run / "best_episodes.json").read_text())
    assert set(t["seed"] for t in best).isdisjoint(t["seed"] for t in evaluation["trials"])
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in records if r["split"] == "train"] == [1, 2]
