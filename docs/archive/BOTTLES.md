# Four-bottle digital twin

![Simulated YAM station with four bottles around a carton](../evidence/bottles-sim.png)

This is a first geometry fit for one static lab layout. Four capped bottles and an open five-panel carton each have a free joint. All grasp and support surfaces participate in MuJoCo contacts. The table is fixed. The two arm drives, finger couplings and contact hulls come from the existing YAM Real2Sim2Real station.

## Run offline

After [setup](../RECONSTRUCTION.md#setup), from the repository root, use a new output directory per run.

```bash
source activate.sh
python -m yam_r2s.simulation.bottles outputs/four --layout examples/bottles.json
python -m pytest tests/test_bottles.py -q
```

For an interactive desktop preview with both arms holding their initial targets, run the following in a graphical session. Close the window to exit.

```bash
MUJOCO_GL=glfw python -m yam_r2s.simulation.bottles "outputs/view-$(date +%s)" --layout examples/bottles.json --view
```

Each build writes scene.xml, layout.json, three camera renders and validation.json. The generated XML uses local mesh paths. Reset MuJoCo to keyframe `capture` for the fitted pose. The Python environment handles this pose automatically.

## Repeat the fit locally

The public layout contains the derived geometry, estimated joint states and intrinsics. The original RGB-D frames stay on the collection machine. Each input folder has top, wrist_1 and wrist_2 subdirectories holding rgb.png, depth.png, depth_m.npy and intrinsics.json. Both captures include the box.

```bash
CAP=../cleo-capture/captures
python -m yam_r2s.simulation.bottles "outputs/fit-$(date +%s)" --pair \
  "$CAP/bottles_20261228_171034" "$CAP/bottles_20261228_171520"
```

The [fitter](../../yam_r2s/reconstruction/bottle_fit.py) uses this particular 640×480 pair. Re-annotate the table patch, rim and wrist landmarks for a different setup. It estimates the tabletop from a clear region, subtracts depth backgrounds, finds four connected components and refines each horizontal bottle centre against the projected silhouette. The estimated top-camera transform sets the origin on the tabletop beneath the optical centre, with X forward, Y left and Z up. The top fit uses the measured intrinsics and assumes zero distortion. Wrist camera assignment is inferred from visible objects. Wrist renders use pinhole intrinsics and nominal I2RT mounts. Lens distortion and the lack of measured joint states limit wrist alignment. The fitted joint angles are simulation seeds only.

The local fit also writes a labelled table-frame cloud and alignment.png. The strip shows the captured overhead image, simulation and mask comparison. Green marks agreement, orange measured foreground alone and blue simulation alone. [Fit metrics](../evidence/bottles-fit.json) use that same overhead image. Bottle IoU was 0.780 and mean absolute depth error was 13.6 mm across 20,522 overlapping bottle pixels. Neither metric covers the whole robot or verifies held-out accuracy. The two outer bottles are cropped. Reflective plastic, simplified profiles, opaque materials and imperfect depth edges all affect the comparison.

## Dimensions and assumptions

Dimios45's [measurement sheet](https://github.com/Dimios45/ora-rl/blob/f9ebb3dd7645fe109f034e9c8078a1756085800b/scripts/real2sim/measurements.md), [bottle fit](https://github.com/Dimios45/ora-rl/blob/f9ebb3dd7645fe109f034e9c8078a1756085800b/scripts/real2sim/SIM.md) and [Tropicana scene](https://github.com/Dimios45/ora-rl/blob/f9ebb3dd7645fe109f034e9c8078a1756085800b/ora_tropicana_scene/README.md) provide dimensions and starting assumptions. The [upstream XML](https://github.com/Dimios45/ora-rl/blob/f9ebb3dd7645fe109f034e9c8078a1756085800b/ora_tropicana_scene/scene.xml) informs the base offsets relative to the overhead camera. No upstream controller, checkpoint or recorded actions are required.

| Item | Model value |
| --- | --- |
| Table | 1600 × 800 × 20 mm, rear edge estimated from overhead view |
| Bases | 583 mm effective spacing, 30 mm above tabletop |
| Carton | 253 × 180 × 130 mm outside, 3.5 mm wall and floor, 140 g |
| mixed and guava | 210 mm high, 66 mm maximum diameter, 30 g each |
| maroon | 285 mm high, 80 mm base diameter, 38 g |
| orange | 260 mm high, 70 mm base diameter, 32 g |

These are priors for this workcell. Object masses, fill levels, inertia, friction, compliance and tracking gains need physical measurements. The profiles approximate empty rigid containers. There is no liquid simulation. The bottle scene has no room walls or catch floor. An object can fall off the rear edge.

## Interface for the Cléo development loop

The [Cléo](https://cleo.blog/) development agent can inspect world state and revise a teacher against a fixed scorer. A student receives camera arrays and robot state through the [policy boundary](../../yam_r2s/training/learning.py). Keep privileged geometry and scores out of student observations. The [PPO trainer](PPO.md) optimizes a privileged teacher for this scene. Automated agent iteration, demonstration collection at scale and transfer remain future work.

```python
import json
from pathlib import Path
from yam_r2s.simulation.bottles import PairGoal, build_xml
from yam_r2s.simulation.station import Env

layout = json.loads(Path("examples/bottles.json").read_text())
env = Env(build_xml(layout), layout["q"])
goal = PairGoal(("maroon", "orange"))
obs = env.reset()
for _ in range(20):
    obs = env.step(env.initial)  # stationary baseline
    diagnostic = goal.update(env)
print(diagnostic)
```

Create a new evaluator each episode and sample every 20 Hz step. Object order is mixed, maroon, orange, guava, carton. Choose any two distinct bottle names. Placement requires carton floor contact, upright orientation, interior clearance and release from robot contact. Success requires exactly that pair placed and stable with the carton for 0.5 seconds. This checks placement only. A future pick-and-place benchmark should additionally track prior lift and collateral motion of the other bottles.

The [contact regression](../../tests/test_bottles.py) starts from open jaws straddling the tall bottles, lifts both by contact and lowers them before opening. A separate gravity-drop fixture tests the scorer. Neither test solves reaching or transport from the captured pose.
