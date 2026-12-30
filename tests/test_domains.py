import json
from pathlib import Path

import numpy as np
import pytest

from yam_r2s.simulation.domains import EXTRA, HELD_OUT, TRAIN, radius, sample
from yam_r2s.simulation.packing import N_FEATURES, Packing

LAYOUT = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())


@pytest.mark.parametrize("domain", ["mixed", "wide", "novel"])
def test_domains(domain):
    shapes = set()
    for seed in range(50):
        profiles, case = sample(LAYOUT, seed, domain)
        shapes.update(v["family"] for v in case["bottles"].values())
        for xy, (_, parts, _) in zip(case["xy_m"], profiles.values(), strict=True):
            assert xy[0] + radius(parts) <= 0.561
    assert shapes == (set(HELD_OUT) if domain == "novel" else set(TRAIN) | {"maroon", "orange"})
    task = Packing(LAYOUT, domain, True)
    state = task.reset(71, 0.012)
    case = task.case
    assert task.env.data.ncon == 0
    assert state.shape == (N_FEATURES + EXTRA,)
    for name, item in case["bottles"].items():
        m = task.env.model
        assert m.body(name).mass[0] == pytest.approx(item["mass_kg"])
        assert m.geom(f"{name}_0").friction[0] == pytest.approx(item["friction"])
        assert m.geom(f"{name}_0").size[0] > 0
    assert m.body("carton").mass[0] == pytest.approx(case["carton_mass_kg"])
    task.env.step(task.q, 100)
    np.testing.assert_allclose(task.env.observe()["objects"][:, 2], 0, atol=0.002)
    np.testing.assert_array_equal(task.reset(71, 0), state)
    assert task.case == case


def test_baseline_same_cases():
    task = Packing(LAYOUT, "mixed")
    obs = task.reset(12, 0)
    improved = Packing(LAYOUT, "mixed", True)
    obs2 = improved.reset(12, 0.012)
    np.testing.assert_array_equal(obs, obs2[:N_FEATURES])
    assert task.case == improved.case


def test_close_target_can_use_shorter_approach():
    task = Packing(LAYOUT, "wide", True)
    task.reset(3327585243450741408187195326469, 0)
    _, _, info = task.step([0.3, 0, 0, 0])
    assert task.steps > 0
    assert info is None or info["reason"] != "joint_limit"
