import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from yam_r2s.simulation.adaptive_env import (
    ACTIONS,
    CENTER,
    PRIVILEGED,
    PROPRIO,
    SCALE,
    STATE,
    AdaptivePacking,
    wrist_ik,
)
from yam_r2s.simulation.adaptive_views import HEIGHT, WIDTH, Views
from yam_r2s.train_adaptive import evaluation_cases, mode_at, paired_outcomes, training_cases

LAYOUT = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())


def test_closed_loop_yaw_and_original_goal():
    task = AdaptivePacking(LAYOUT)
    m, d = task.env.model, task.env.data
    for turn in [-0.24, 0.0, 0.24]:
        point = np.array([0.43, 0.06, 0.13])
        d.qpos[:6] = wrist_ik(point, turn)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.site_xpos[0], point + task.bases[0], atol=5e-5)
        angle = np.arctan2(d.site_xmat[0, 5], d.site_xmat[0, 2])
        assert angle == pytest.approx(np.arctan2(point[1], point[0]) + turn, abs=5e-5)
    task.begin(0, "fixed")
    a = np.zeros(ACTIONS)
    obs = task.observe_policy()
    with pytest.raises(ValueError):
        task.step_policy(a + 1.1, obs["pose"])
    assert [obs[k].size for k in ("proprio", "state", "critic")] == [PROPRIO, STATE, PRIVILEGED]
    while not task.done:
        prior = task.steps
        reward, info = task.step_policy(a, task.observe_policy()["pose"])
        assert np.isfinite(reward) and 1 <= task.steps - prior <= 4
    assert info["success"] and all(info["lifted"]) and task.last["success"]
    assert info["steps"] == 400 and info["decisions"] >= 100
    assert len(info["release_speed"]) == 2


def test_matched_clutter_perturbation_and_visual_scene():
    task = AdaptivePacking(LAYOUT)
    task.begin(37, "mixed")
    base = task.start.copy()
    task.begin(37, "clutter", textures=True)
    assert task.env.model.geom("table").matid[0] >= 0
    np.testing.assert_allclose(task.start[[1, 2, 4]], base[[1, 2, 4]])
    assert not np.allclose(task.start[[0, 3]], base[[0, 3]])
    before = task.observe_policy()
    views = Views(task, True)
    try:
        rgb = views.capture(task)
        assert rgb.shape == (HEIGHT * 3 // 2, WIDTH, 3) and rgb.dtype == np.uint8
        assert rgb[:HEIGHT].std() > 1
        np.testing.assert_array_equal(task.observe_policy()["state"], before["state"])
    finally:
        views.renderer.close()
    task.begin(12, "recovery")
    start = task.start.copy()
    while not task.done and not task.pushed[0]:
        task.step_policy(np.zeros(ACTIONS), task.observe_policy()["pose"])
    assert task.pushed[0] and not task.env.data.xfrc_applied.any()
    task.begin(12, "recovery")
    np.testing.assert_array_equal(task.start, start)
    assert not any(task.pushed)


def test_corrections_change_reach_and_retry_is_bounded():
    task = AdaptivePacking(LAYOUT)
    task.begin(0, "fixed")
    xyz = task.observe_policy()["pose"] * SCALE + CENTER
    nominal = task._command(np.zeros(5), xyz)
    moved = xyz.copy()
    moved[1] += 0.055
    assert not np.allclose(task._command(np.zeros(5), moved), nominal)
    assert not np.allclose(task._command(np.array([0, 0.7, 0, 0.3, 0]), xyz), nominal)
    a = np.zeros(ACTIONS)
    a[-1] = 1
    while task.stage != 3 and not task.done:
        task.step_policy(a, task.observe_policy()["pose"])
        assert task.decisions < 50
    assert task.retried == [True, False] and task.stage == 3


def test_seed_splits_and_schedule():
    cfg = dict(seed=42, role="student", bc=2, dagger=2, batch=32)
    assert [mode_at(cfg, j) for j in range(1, 6)] == ["bc", "bc", "dagger", "dagger", "rl"]
    cases = training_cases(cfg, 1, 3, [])
    assert cases[0][0] == cases[1][0] and cases[0][1] != cases[1][1]
    assert set(d for _, d in cases) <= {"mixed", "spread", "clutter", "recovery"}
    splits = [
        cases,
        training_cases(dict(cfg, role="teacher"), 1, 3, []),
        evaluation_cases(cfg, 32),
        evaluation_cases(cfg, 32, 0),
        evaluation_cases(cfg, 32, 1),
    ]
    seen = set()
    for group in splits:
        seeds = {seed for seed, _ in group}
        assert not seen & seeds
        seen.update(seeds)


def test_student_uses_no_privileged_commands_and_training_updates():
    torch = pytest.importorskip("torch")
    from yam_r2s.training.adaptive_policy import Student, Teacher, chunks, optimize
    from yam_r2s.training.adaptive_rollout import collect

    torch.manual_seed(13)
    model = Student()
    teacher = Teacher()
    fake = 0.0
    commands = []

    def exchange(ids, op, items):
        assert ids == [0]
        obs = dict(
            proprio=np.zeros(PROPRIO, np.float32),
            pose=np.full(7, fake, np.float32),
            aux=np.zeros(4, np.float32),
            state=np.full(STATE, fake, np.float32),
            critic=np.full(PRIVILEGED, fake, np.float32),
            rgb=np.zeros((360, 320, 3), np.uint8),
        )
        if op == "reset":
            return [obs]
        action, pose = items[0]
        commands.append(np.r_[action, pose])
        return [(None, 1.0, {"success": True})]

    for value in [0.0, 1.0]:
        fake = value
        collect(model, exchange, [(0, "mixed")], 1)
    np.testing.assert_array_equal(*commands)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    for mode in ("bc", "dagger", "rl"):
        if mode == "rl":
            model.freeze_localization()
        before = model.pose.weight.detach().clone()
        rows, _ = collect(model, exchange, [(0, "mixed")], 1, mode, teacher)
        batches = chunks(rows, True)
        assert batches[0]["valid"].sum() == 1
        stats = optimize(model, optimizer, batches, mode, 1, 1)
        assert np.isfinite(list(stats.values())).all()
        assert torch.equal(model.pose.weight, before) == (mode == "rl")
    np.testing.assert_array_equal(commands[2][-7:], np.ones(7))
    assert not np.allclose(commands[3][-7:], np.ones(7))


def test_paired_results_use_seeds():
    policy = [dict(seed=7, success=True), dict(seed=1, success=False), dict(seed=6, success=True)]
    variant = [dict(seed=6, success=True), dict(seed=7, success=False), dict(seed=1, success=True)]
    assert paired_outcomes(policy, variant) == dict(policy_only=1, variant_only=1, same_outcome=1)
    with pytest.raises(ValueError):
        paired_outcomes(policy, variant[:2])


def test_pack04_fixed_assets_and_carton():
    from yam_r2s.simulation.adaptive_env import LAB

    task = AdaptivePacking(LAYOUT)
    model = task.env.model
    colors = model.geom_rgba.copy()
    sizes = model.geom_size.copy()
    carton = model.qpos0[-7:].copy()
    for domain, span in LAB.items():
        for seed in range(6):
            task.begin(seed, domain, textures=True)
            assert task.case is None
            assert task.env.model is model
            np.testing.assert_array_equal(model.geom_rgba, colors)
            np.testing.assert_array_equal(model.geom_size, sizes)
            np.testing.assert_array_equal(task.env.data.qpos[-7:], carton)
            shift = np.abs(task.start[:4, :2] - task.nominal[:4, :2])
            assert np.all((shift > 0) & (shift <= span))
    cfg = dict(seed=42, role="student", batch=16, pack04=True)
    assert {d for _, d in training_cases(cfg, 1, 3, [])} == {"lab"}
    assert {d for _, d in evaluation_cases(cfg, 16)} == {"lab"}


def test_high_side_grasp_with_contacts():
    task = AdaptivePacking(LAYOUT)
    task.begin(0, "lab")
    heights = []
    while not task.done:
        i, stage = task.arm, task.stage
        _, info = task.step_policy(np.zeros(7), task.observe_policy()["pose"])
        if stage == 2 and task.stage == 3:
            assert task._pinched(i)
            heights.append(task.env.data.site_xpos[i, 2])
    np.testing.assert_allclose(heights, [0.250, 0.244], atol=0.010)
    assert info["success"] and all(info["lifted"]) and not info["disturbed"]
