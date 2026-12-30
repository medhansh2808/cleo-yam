import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("json_numpy")
pytest.importorskip("requests")


def test_measured_trajectory_and_rejections(tmp_path):
    from yam_r2s.legacy.serve_student import DEFAULT_CONTRACT, Episode, Plan, check_start

    layout = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())
    q = np.array(layout["q"])
    start = q.copy()
    start[0, 0] += 0.01
    check_start(start, q)
    plan = Plan(layout, start)
    plan.generate(layout["bottle_xy_m"][1], np.zeros(4))
    path = np.stack([start, *plan.pending])
    assert np.abs(np.diff(path[:, :, :6], axis=0)).max() <= 0.07
    assert np.abs(np.diff(path[:, :, 6], axis=0)).max() <= 0.10
    np.testing.assert_allclose(path[:, 1], np.tile(start[1], (len(path), 1)))
    assert len(plan.pending) % 6 == 0
    start[1, 0] += 0.4
    with pytest.raises(ValueError, match="start"):
        check_start(start, q)
    episode = Episode(None, tmp_path, None, None)
    with pytest.raises(ValueError, match="Stale"):
        episode.act(
            dict(
                state=q.ravel(),
                timestamp=time.time() - 10,
                normalization_tag=DEFAULT_CONTRACT.norm_tag,
            )
        )
    assert episode.plan is None


def test_empty_and_swapped_images(tmp_path):
    from yam_r2s.legacy.serve_student import Episode
    from yam_r2s.legacy.skill_views import crop_windows

    layout = json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text())
    student = SimpleNamespace(windows=crop_windows(layout))
    image = np.full((480, 640, 3), 50, np.uint8)
    ref = SimpleNamespace(frames={"top": [SimpleNamespace(rgb=image)]})
    episode = Episode(student, tmp_path, ref, None)
    episode.image_check(image, 0)
    changed = image.copy()
    changed[student.windows[2]] = 220
    with pytest.raises(ValueError, match="changed"):
        episode.image_check(changed, 0)
