import numpy as np
import pytest
from r2s2r.real2sim.calibration.extrinsics import make_pose

from yam_r2s.fixtures import truth
from yam_r2s.learning import policy_teacher, rollout, save_demo, tracking_error, transitions
from yam_r2s.recording import SIDES
from yam_r2s.station import Chain, Env, Physics, scene_xml


@pytest.fixture(scope="module")
def cal():
    return truth(Chain())


def test_contact_lift_and_release(cal):
    # Synthetic initial conditions only. The fingers and boxes start apart.
    q = np.tile([0, 1.4, 0.8, -0.98, 0, 0, 0.95], (2, 1))
    table = dict(
        T=make_pose(np.eye(3), [0.10, -0.085, -0.02]),
        size=[0.94, 1.10, 0.04],
        rgb=[0.51, 0.48, 0.43],
    )
    boxes = [
        dict(
            T=make_pose(np.eye(3), cal["bases"][s][:3, 3] + [0.207, 0, 0.035]),
            size=[0.04, 0.04, 0.057],
            rgb=[1, 0, 0],
        )
        for s in SIDES
    ]
    env = Env(scene_xml(cal, table, boxes), q)
    m, d = env.model, env.data
    assert (m.nu, m.neq, m.nq) == (14, 2, 30)
    assert d.ncon == 0

    def contacts():
        return {frozenset(m.body(m.geom_bodyid[g]).name for g in c.geom) for c in d.contact}

    settled = env.step(q, 150)
    assert contacts() == {frozenset(("world", f"object_{i}")) for i in range(2)}
    np.testing.assert_allclose(settled["objects"][:, 2], 0.0285, atol=0.0005)
    q[:, 6] = 0
    env.step(q, 250)
    for _ in range(10):
        q[:, 2] += 0.02
        lifted = env.step(q)
    assert np.all(lifted["objects"][:, 2] > settled["objects"][:, 2] + 0.035)
    for i, side in enumerate(SIDES):
        for tip in SIDES:
            assert frozenset((f"object_{i}", f"{side}_tip_{tip}")) in contacts()
        assert 0.38 < lifted["q"][i, 6] < 0.45
    q[:, 6] = 0.95
    released = env.step(q, 400)
    np.testing.assert_allclose(released["objects"][:, 2], 0.0285, atol=0.001)
    np.testing.assert_allclose(env.reset()["objects"][:, 2], 0.035)
    q[1, 2] = 7
    with pytest.raises(ValueError, match="joint range"):
        env.step(q)


def test_rollout_and_identification(cal, tmp_path):
    q = np.tile([0, 0.9, 1.0, -0.3, 0, 0, 0.75], (2, 1))

    def factory(params):
        return Env(scene_xml(cal, None, [], params), q)

    def policy(state, images):
        assert images["rgb_top"].shape == (480, 848, 3)
        state[0, 0] += 0.1
        return state

    demo = rollout(factory(Physics()), policy_teacher(policy), 3, roles=["top"])
    np.testing.assert_allclose(demo["q"][0], q)
    assert demo["q"][1, 0, 0] > 0 and abs(demo["q"][1, 1, 0]) < 1e-6
    path = tmp_path / "demo"
    save_demo(path, demo, "synthetic", "joint sweep", "test")
    rows = list(transitions(path))
    assert len(rows) == 3
    obs, action, nxt = rows[0]
    assert set(obs) == {"state", "time_s", "rgb_top", "depth_top"}
    np.testing.assert_allclose([obs["state"][6], action[13]], 0.25)
    np.testing.assert_array_equal(nxt["state"], rows[1][0]["state"])
    assert nxt["time_s"] == pytest.approx(0.05)
    good = tracking_error(factory, Physics(), demo)
    bad = tracking_error(factory, Physics(gain_scale=0.5), demo)
    assert good["joint_rmse_rad"].max() < 1e-10
    assert bad["joint_rmse_rad"][0, 0] > 0.001
