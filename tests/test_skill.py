import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_no_privileged_student_inputs():
    from yam_r2s.legacy.skill_policy import SkillPolicy, rollout
    from yam_r2s.legacy.skill_views import SIZE, anchors

    layout = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())
    policy = SkillPolicy().eval()

    def collect(fake_position):
        cmds = []

        def exchange(active, op, items):
            assert active == [0]
            if op == "reset":
                return [np.full(46, fake_position)]
            if op == "skill_views":
                return [
                    (
                        np.zeros((3, 3, SIZE, SIZE), dtype=np.uint8),
                        np.zeros(18, dtype=np.float32),
                        np.full(2, fake_position),
                    )
                ]
            assert op == "student_step"
            action, xy = items[0]
            assert abs(action).max() <= 1
            assert abs(xy - anchors(layout)[len(cmds)]).max() <= 0.030001
            cmds.append(np.r_[action, xy])
            return [(np.full(46, fake_position), 0, {} if len(cmds) == 4 else None)]

        rollout(exchange, layout, [0], "cpu", policy=policy)
        return cmds

    np.testing.assert_array_equal(collect(-1), collect(1))


def test_train_correct_resume_and_evaluate(tmp_path):
    from yam_r2s.legacy.train_skill import load, seeds
    from yam_r2s.training.ppo import Teacher

    # The constant teacher here is the physical regression trajectory from test_packing.
    teacher = Teacher(True)
    actions = torch.tensor(
        [[0.3, 0, 0, 0], [0.53, 0, -0.5, 0], [0.3, 0, 0, 0], [-0.53, 0, -0.5, 0]]
    )
    with torch.no_grad():
        teacher.actor[-1].bias.copy_(torch.atanh(actions.flatten()))
    layout = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())
    expert = tmp_path / "expert.pt"
    torch.save(
        dict(
            spec="cleo.ppo/v1",
            model=teacher.state_dict(),
            update=1,
            config=dict(layout=layout, domain="mixed"),
        ),
        expert,
    )
    run = tmp_path / "student"

    def cli(*args):
        subprocess.run(
            [sys.executable, "-m", "yam_r2s.legacy.train_skill", "--workers", "1", *args],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "LP_NUM_THREADS": "1"},
            timeout=180,
        )

    cli(
        "--run",
        run,
        "--teacher",
        expert,
        "--demos",
        "1",
        "--epochs",
        "1",
        "--rollouts",
        "1",
        "--rounds",
        "1",
        "--fine-epochs",
        "1",
        "--validation",
        "1",
        "--episodes",
        "1",
    )
    latest = load(run / "latest.pt")
    assert latest["round"] == 1
    assert latest["config"]["domain"] == "fixed"
    assert latest["optimizer"]["state"][0]["step"] == 2
    assert load(run / "data-01-00000.pt")["data"][0].shape[1:] == (3, 3, 96, 96)
    test = json.loads((run / "test.json").read_text())
    assert test["round"] == load(run / "best.pt")["round"]
    assert test["trials"][0]["seed"] == seeds(2, 0, 0, 1)[0]
    assert test["trials"][0]["decisions"]
    before = (run / "best.pt").stat().st_mtime_ns
    cli("--resume", run)
    assert before == (run / "best.pt").stat().st_mtime_ns
    report = tmp_path / "new.json"
    cli("--evaluate", run / "best.pt", "--report", report, "--episodes", "1", "--test-set", "1")
    trial = json.loads(report.read_text())["trials"][0]
    assert trial["seed"] not in {seeds(s, 0, 0, 1)[0] for s in (0, 1, 2)}


def test_resume_gather_and_stream_saved_chunks(tmp_path):
    from yam_r2s.legacy.skill_policy import SkillPolicy, fit
    from yam_r2s.legacy.train_skill import dataset, gather, save

    # Two complete rounds plus already collected data for the interrupted third fit.
    for r in range(3):
        data = (
            torch.full((4, 3, 3, 96, 96), r, dtype=torch.uint8),
            torch.zeros(4, 18),
            torch.arange(4),
            torch.zeros(4, 2),
            torch.zeros(4, 4),
            torch.ones(4),
        )
        save(tmp_path / f"data-{r:02d}-00000.pt", dict(data=data, accepted=1, attempts=1))
    # Recollection would try to call the absent simulation worker.
    gather(tmp_path, {"rollouts": 1}, 2, 1, None, None, None, "cpu")
    rows = dataset(tmp_path, 2)
    assert len(rows.datasets) == 3
    assert len(rows) == 12
    assert [int(rows[i][0][0, 0, 0, 0]) for i in (0, 4, 8)] == [0, 1, 2]
    model = SkillPolicy()
    sizes = []
    model.register_forward_pre_hook(lambda m, args: sizes.append(len(args[0])))
    fit(model, torch.optim.AdamW(model.parameters()), rows, 1, 5, False)
    assert sizes == [5, 5, 2]


def test_recording_probe_matches_policy_position():
    from yam_r2s.legacy.skill_policy import SkillPolicy

    policy = SkillPolicy().eval()
    rgb = torch.randint(256, (4, 3, 3, 96, 96), dtype=torch.uint8)
    phase = torch.arange(4)
    with torch.inference_mode():
        xy, _ = policy.predict(rgb, torch.randn(4, 18), phase)
        torch.testing.assert_close(policy.localize(rgb[:, 0], phase), xy)


def test_depth_evidence_distinguishes_missing_depth_from_empty_table():
    from yam_r2s.legacy.check_recording import support

    center = np.array([0.5, 0.3])
    table = np.tile([0.5, 0.3, 0], (200, 1))
    cap = np.tile([0.5, 0.3, 0.25], (150, 1))
    assert support(table[:0], center)["status"] == "insufficient_depth"
    assert support(table, center)["status"] == "no_tall_object_support"
    assert support(np.vstack([table, cap]), center)["status"] == "tall_object"
    assert support(np.vstack([table, cap + [0.1, 0, 0]]), center)["tall_points"] == 0
