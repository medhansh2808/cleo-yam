import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yam_r2s.simulation.adaptive_env import PROPRIO  # noqa: E402
from yam_r2s.simulation.pack05_views import Pair  # noqa: E402
from yam_r2s.train_detector import examples  # noqa: E402
from yam_r2s.training.pack05 import VisualStudent  # noqa: E402

LAYOUT = dict(
    json.loads((Path(__file__).parents[1] / "examples/bottles.json").read_text()), pack05=True
)


def test_two_bottle_controller():
    task = Pair(LAYOUT)
    task.begin(11, "lab")
    m = task.env.model
    assert all(m.body(n).geomnum[0] == 0 for n in ("mixed", "guava"))
    assert all(m.body(n).geomnum[0] > 0 for n in ("maroon", "orange", "carton"))
    np.testing.assert_allclose(task.start[4], task.nominal[4])
    while not task.done:
        _, result = task.step_policy(np.zeros(7), task.observe_policy()["pose"])
    assert result["success"] and all(result["lifted"])
    task.pretraining = True
    task.begin(11, "lab")
    assert not np.allclose(task.start[4], task.nominal[4])


def test_pack05_detector_and_memory():
    x, y, present = examples(LAYOUT, 8, 17)
    assert not present[3].any() and present[4].all()
    net = VisualStudent(LAYOUT)
    net.detector.requires_grad_(True)
    loss = net.detector.loss(x.permute(0, 3, 1, 2).float() / 255 - 0.5, y, present)
    loss.backward()
    assert torch.isfinite(loss) and net.detector.absent.grad.abs().sum() > 0
    net.freeze_localization()
    pixels = torch.zeros((1, 2, 360, 320, 3), dtype=torch.uint8)
    pixels[0, :, :240] = x[:2]
    mu, pose, aux, h = net.act(pixels, torch.zeros((1, 2, PROPRIO)), torch.zeros(1, 256))
    assert mu.shape == pose.shape == (1, 2, 7)
    assert aux.shape == (1, 2, 8) and h.shape == (1, 256)
    mu.sum().backward()
    assert net.offset.weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip(tmp_path):
    from yam_r2s.train_adaptive import restore, spec_for

    cfg = dict(role="student", pack05=True, pack04=True, layout=LAYOUT)
    path = tmp_path / "student.pt"
    net = VisualStudent(LAYOUT)
    torch.save(dict(config=cfg, model=net.state_dict(), spec=spec_for(cfg)), path)
    restored, ckpt = restore(path, "cpu")
    assert ckpt["spec"] == "cleo.pack05-student/v1"
    torch.testing.assert_close(net.detector.grid, restored.detector.grid)
