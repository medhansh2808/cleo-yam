import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "examples"


def test_layout_support_and_coverage():
    from yam_r2s.simulation.pack05_views import CaptureObjects, Pair, sample_xy, station_layout

    layout = station_layout(json.loads((ROOT / "bottles.json").read_text()))
    xy = np.array([sample_xy(layout, j, 0.020) for j in range(500)])
    assert np.all(xy[:, :, 0] + [0.040, 0.038] <= 0.561)
    for center in (layout["previous_xy_m"], layout["bottle_xy_m"][1:3]):
        assert np.all((xy.min(0) <= center) & (xy.max(0) >= center))
    task = Pair(layout)
    task.begin(42, "lab")
    np.testing.assert_allclose(task.start[4, :2], layout["bin_xy_m"])
    crops = CaptureObjects(layout)
    empty = np.zeros((240, 320, 3), dtype=np.uint8)
    assert not crops.paste(empty.copy(), task, [False] * 3).any()
    assert crops.paste(empty.copy(), task, [True] * 3).any()
    for role, mount in layout["wrist_mounts"].items():
        np.testing.assert_allclose(
            task.env.model.body(role.split("_")[0] + "_camera").pos,
            np.array(mount)[:3, 3],
            atol=1e-6,
        )


def test_profile_crop():
    pytest.importorskip("torch")
    from yam_r2s.check_pack05 import aligned_top

    layout = json.loads((ROOT / "station05/station.json").read_text())
    im = np.arange(480 * 848 * 3, dtype=np.uint8).reshape(480, 848, 3)
    p = dict(
        height=480,
        width=848,
        fx=604.12683,
        fy=603.53583,
        cx=427.15631,
        cy=241.73692,
        coefficients=[0] * 5,
    )
    out, _ = aligned_top(im, p, layout)
    np.testing.assert_array_equal(out, im[:, 104:744])
    with pytest.raises(ValueError):
        aligned_top(im, dict(p, cx=323), layout)


def test_recover_carton_pose():
    pytest.importorskip("scipy")
    from yam_r2s.reconstruction.fit_pack05 import fit_box, project, rim

    layout = json.loads((ROOT / "station05/station.json").read_text())
    T = np.array(layout["top_pose"])
    K = np.array(layout["profiles"]["top"]["K"])
    x = np.array([0.427, -0.03, 0.04])
    actual, err = fit_box(project(rim(x), T, K), T, K, [0.412, 0, 0])
    np.testing.assert_allclose(actual, x, atol=1e-6)
    assert err < 1e-5


def test_blank_overhead_rejected():
    torch = pytest.importorskip("torch")
    from yam_r2s.training.pack05 import Detector

    model = Detector(json.loads((ROOT / "station05/station.json").read_text()))
    with pytest.raises(ValueError, match="flat overhead"):
        model(torch.full((1, 3, 240, 320), -0.5))
