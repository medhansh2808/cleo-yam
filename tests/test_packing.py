import json
from pathlib import Path

import numpy as np
import pytest

from yam_r2s.simulation.packing import N_FEATURES, Packing


def test_complete_physical_rollout():
    # A hand-selected regression fixture, never used to train PPO.
    task = Packing(json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text()))
    obs = task.reset(0, 0, record=True)
    assert obs.shape == (N_FEATURES,)
    with pytest.raises(ValueError):
        task.step(np.full(4, 1.1))
    for i, action in enumerate(
        [[0.3, 0, 0, 0], [0.53, 0, -0.5, 0], [0.3, 0, 0, 0], [-0.53, 0, -0.5, 0]]
    ):
        obs, reward, info = task.step(action)
        assert np.isfinite(reward)
        assert (info is None) == (i < 3)
    assert obs is None
    assert info["success"] and all(info["lifted"]) and not info["disturbed"]
    assert len(task.trace) == info["steps"] == 400
    assert set(info["placed"]) == {"maroon", "orange"}
    with pytest.raises(RuntimeError):
        task.step(np.zeros(4))
    first = task.reset(1, 0.012)
    np.testing.assert_array_equal(task.reset(1, 0.012), first)
    assert not np.array_equal(first, task.reset(2, 0.012))
    assert not task.last["success"] and not any(task.lifted)
