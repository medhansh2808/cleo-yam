import json
from pathlib import Path

import numpy as np
import pytest

from yam_r2s.simulation.bottles import PairGoal, build_xml, score_frame
from yam_r2s.simulation.station import Env

PAIR = ("maroon", "orange")


@pytest.fixture
def layout():
    return json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())


def test_scene_reset(layout):
    env = Env(build_xml(layout), layout["q"])
    assert env.model.neq == 2 and env.model.nq == 16 + 5 * 7
    assert env.data.ncon == 0
    start = env.observe()["objects"]
    settled = env.step(env.initial, 1000)["objects"]
    np.testing.assert_allclose(start[:, :2], settled[:, :2], atol=0.001)
    np.testing.assert_allclose(settled[:, 2], 0, atol=0.001)
    assert not score_frame(env, PAIR)["placed"]
    with pytest.raises(ValueError):
        score_frame(env, ["mixed", "mixed"])
    np.testing.assert_allclose(start, env.reset()["objects"])


def test_bimanual_contact(layout):
    # Separate physics test. Open grippers initially straddle the two tall bottles.
    a = np.tile([0.0, 2.0878601, 0.76324547, 1.32461096, 0, 0, 0.98], (2, 1))
    a[:, 0] = [0.041, 0.057]
    env = Env(build_xml(layout), a)
    assert env.data.ncon == 0
    env.step(a, 150)
    a[:, 6] = 0.48
    env.step(a, 250)
    for _ in range(10):
        a[:, 2] += 0.015
        obs = env.step(a)
    assert np.all(obs["objects"][1:3, 2] > 0.035)
    contacts = {
        frozenset(env.model.body(env.model.geom_bodyid[g]).name for g in c.geom)
        for c in env.data.contact
        if c.efc_address >= 0
    }
    for side, name in zip(("left", "right"), PAIR, strict=True):
        for tip in ("left", "right"):
            assert frozenset([name, f"{side}_tip_{tip}"]) in contacts
    assert not score_frame(env, PAIR)["exact_pair"]
    for _ in range(10):
        a[:, 2] -= 0.015
        env.step(a)
    a[:, 6] = 0.99
    released = env.step(a, 400)
    assert not score_frame(env, PAIR)["robot_contact"]
    np.testing.assert_allclose(released["objects"][:, 2], 0, atol=0.002)


def test_goal_requires_settled_floor_contacts(layout):
    # Scoring fixture only. Both bases start above the carton floor and fall under gravity.
    x, y = layout["bin_xy_m"]
    layout["bottle_xy_m"][1:3] = [[x - 0.055, y], [x + 0.055, y]]
    from xml.etree import ElementTree as ET

    root = ET.fromstring(build_xml(layout))
    for name in PAIR:
        body = root.find(f".//body[@name='{name}']")
        body.set("pos", " ".join(body.get("pos").split()[:2] + ["0.015"]))
    env = Env(ET.tostring(root, encoding="unicode"), layout["q"])
    assert env.data.ncon == 0
    goal = PairGoal(PAIR)
    assert not goal.update(env)["exact_pair"]
    for i in range(30):
        env.step(env.initial)
        result = goal.update(env)
        if i < 10:
            assert not result["success"]
    assert result["success"]
    assert not score_frame(env, ["mixed", "guava"])["exact_pair"]
    env.reset()
    assert not goal.update(env)["success"]
