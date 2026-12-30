# Cléo-YAM

An independent Real2Sim2Real research project for two I2RT YAM arms. The goal is to develop a manipulation skill from a real scene and a task description, without human demonstrations of that task.

- **[Cléo](https://cleo.blog/)** guides how we develop skills. An agent builds and tests a teacher in simulation. A student learns from the teacher's demonstrations using camera images and robot state. When the student fails, the teacher can take over in simulation and supply corrections.
- **[InSpatio-R2S2R](https://github.com/inspatio/InSpatio-R2S2R)** supplies calibration and silhouette tools. We adapt the reconstruction, demonstration and evaluation workflow to YAM hardware, MuJoCo and KARMA.

**What runs today** — RGB-D reconstruction of tabletop boxes, calibrated camera rendering, alignment metrics, bimanual contact simulation, demonstration recording, teacher takeover, a PPO packing teacher and neural student training with three simulated cameras. The offline tests use synthetic fixtures, a layout fitted to lab RGB-D captures and scripted controllers. Automated agent iteration and real-world transfer are future work. The lab fit measures image alignment. Physical manipulation remains untested.

[Train the Pack05 two-bottle student](docs/PACK05.md) · [Train Pack04 and export successful demos](docs/PACK04.md) · [Train Pack03 teacher and student](docs/ADAPTIVE_TRAINING.md) · [Train the original vision student](docs/STUDENT.md) · [Train the PPO teacher](docs/PPO.md) · [Four-bottle digital twin](docs/BOTTLES.md) · [Development roadmap](docs/ROADMAP.md) · [Lab capture commands](LAB.md) · [Synthetic evidence](docs/evidence/README.md)

## Setup

Start in the parent directory for a new clone, or skip the first two commands in an existing checkout. Use Linux x86-64 with Bash, `uv` and a working OpenGL backend. Setup fetches the pinned KARMA, I2RT and InSpatio checkouts under `.deps/` and installs the tested Python 3.12 environment. It uses their source trees directly.

```bash
git clone https://github.com/medhansh2808/cleo-yam.git
cd cleo-yam
bash setup.sh
source activate.sh
python -m pytest tests -ra
ruff check .
ruff format --check .
RUN="outputs/fixture-$(date +%s)"
python -m yam_r2s synthetic "$RUN"
```

EGL is the default. Set `MUJOCO_GL=osmesa` before sourcing `activate.sh` to render in software on a system with OSMesa. This workflow runs without connected devices or a model server. The synthetic command creates ChArUco images, recorded-style RGB-D, fixture truth, fitted transforms, a generated world and validation reports. Use a fresh output directory.

KARMA regression tests use the same environment.

```bash
python -m pytest tests .deps/karma/tests/test_camera_poses.py .deps/karma/tests/test_cameras.py \
  .deps/karma/tests/test_rigs.py .deps/karma/tests/test_protocol.py .deps/karma/tests/test_record.py -ra
```

Replay just the reconstruction, for example to compare all-view fusion against the default right-wrist holdout.

```bash
python -m yam_r2s build "$RUN/fit/calibration.json" "$RUN/scene" "$RUN/fused" \
  --use top left_wrist right_wrist
```

## What was reused

| Source inspected | Decision |
| --- | --- |
| KARMA `66bcd5e`, `src/openpi_control/{rigs,cameras,camera_poses}.py` | Reuse role order, stream dimensions, ASIC to SDK serial lookup, override parsing and transform validation. The RGB-only reader and illustrative top pose cannot supply calibrated RGB-D. |
| KARMA `native/pi_control/src/pi_topic_zmq.cpp`, `src/openpi_control/{native,protocol,record}.py` | Subscribe through the existing private receive-only subscriber and joint ABI. Decode both followers and preserve native jaw polarity. Use the dataset conversion at the learning boundary. Recheck the private API on upgrades. Existing RGB-only recordings cannot recover metric depth. |
| KARMA `models/arms/Yam/Yam.urdf`, `src/vr_teleop_kit/ik/model.py` | The home joint axes agree with this I2RT model. Some origins differ, e.g. joint 2 height is about 104 vs 113.5 mm. The older IK loader assumes unversioned assets and a different mount. Use one station for FK, cameras, rendering and contacts. Verify the actual revision and joint zeros in the lab. |
| Local I2RT `8ab8d6f`, `i2rt/robot_models/station/yam_station_linear_4310_d405` | Reuse station MJCF, meshes, decomposed collision hulls, inertias, joint limits, TCPs, finger equalities and shipped self-exclusions. The station XML has kinematics and collisions but no drives. Load `motor_params.py` for reflected dynamics and `robots/config/yam_v1.yml` for arm gains. No robot factory. The nominal 610 mm base spacing and CAD poses seed only the synthetic fixture. |
| InSpatio `4a076bb`, `src/r2s2r/real2sim/calibration` | Import `sheets`, `charuco` and `extrinsics` directly. Supply a MuJoCo chain adapter and map top/left_wrist/right_wrist to front/left/right. Reuse measured print scaling, multi-frame corner medians, planar initialization, robot-world hand-eye, robust pixel refinement and fit/holdout residuals. |
| InSpatio `real2sim/{assembly,qc,capture}`, `contracts`, `datasets`, `code_policy` | Use silhouette dilation for robot masks and independent projection in tests. Follow observation/action timing and explicit provenance. PiPER tours, Isaac world replay, task-specific registration and policy execution are separate workflows. The research artifacts below use their own schemas. |

Dependency code and robot assets are fetched from their upstream repositories. The generated MJCF references the local I2RT meshes by an absolute path. Rebuild it after moving machines.

## Frames, simulation and artifacts

Transforms are homogeneous matrices mapping child coordinates into parent coordinates, with metres, radians and column vectors. World is the first overhead-visible fit board's table frame, z up. Optical frames have x right, y down and z forward. The wrist pose is `T_world_base @ FK(q) @ T_gripper_camera`. For rendering the optical camera rotates 180 degrees around x, with separate focal lengths and pixel-centre offsets in MJCF. Fixed and moving camera bodies carry the corresponding optical transforms.

- `fit/observations.json` records the board definition, detections, jitter, roles, stops and joint angles. `fit/calibration.json` contains profiles, both bases, camera mounts, board layout, solver information and fit/holdout errors. Holdouts never enter the fit.
- `result/cloud.npz` holds unprojected, transformed points and RGB after excluding a four-pixel dilation of the rendered robot. The pipeline takes burst medians, ignores missing depth, fits a near-horizontal plane by RANSAC and SVD, clusters in a 4 mm XY grid, and fits oriented rectangles to upper surfaces. `scene.json` stores full box dimensions, centre transforms, table support, colors, dynamics assumptions, camera views, input paths and measured joints.
- `scene.xml` has one free joint per object and a static box table. Load keyframe `capture` in MuJoCo or call `load_env`. At 2 ms per physics step, 25 steps give a 20 Hz action rate. Both arms use force-bounded position servos, ideal robot gravity compensation and coupled jaw slides. Jaw leader effort is capped at 100 N. Only reset initializes positions. Every interaction uses MuJoCo dynamics and contacts. Collision hulls and site markers are hidden only from rendering.
- Each role has an NPZ with simulated RGB, optical depth and geometry IDs, and a PNG showing input, render, 50% overlay and signed depth error. Red means simulated depth is farther, blue closer, yellow missing on one side. Red/blue saturate at 51 mm.
- `validation.json` reports initial contacts/penetration and per-view depth support IoU, common-valid depth MAE, RMSE, bias, p95, full-frame 8-bit RGB MAE and bidirectional Canny-edge distance. Object IoU compares rendered object IDs with measured foreground above 12 mm inside the table footprint, excluding the projected robot and invalid input pixels. Object depth MAE uses common-valid pixels in that union. Undefined foreground or edge metrics are null. No common depth is an error. Check coverage alongside errors. Views marked `used_for_geometry` are in-sample.

## Synthetic evidence and limits

One deterministic run used ten fit stops, three holdouts and a two-box scene at 848×480. The board images are perspective warps, with ideal plane depth and no arm occlusions. The fixed top view repeats. Scene input uses the known MuJoCo station. The independent projection test also intersects rays with a target box. Numbers below are synthetic only.

| Camera | Holdout corner RMS (px) | Used for reconstruction | Depth MAE / RMSE (mm) | Object IoU | RGB MAE (0–255) | Edge distance (px) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Top | 0.203 | yes | 5.31 / 47.13 | 0.911 | 18.66 | 2.21 |
| Left wrist | 0.144 | yes | 0.84 / 11.83 | 0.970 | 28.11 | 2.20 |
| Right wrist | 0.079 | no | 1.27 / 13.82 | 0.929 | 29.02 | 1.90 |

Depth discontinuities can dominate RMSE. The held-out right wrist still had 3.51 mm object-region depth MAE. A separate simulation test closes both grippers on two free blocks, checks both fingertip contacts per block, lifts them about 45 mm and releases them onto the table. Another test runs librealsense alignment with software sensors. These checks give no real camera, robot or task success measurements.

The visible support rectangle can crop the real tabletop. Its assumed thickness is 40 mm. Boxes must be separated, upright and resting on one plane with sufficient visible flat top area. Yaw is ambiguous modulo 180 degrees, or 90 for a square. Occlusion shrinks estimates. Touching objects can merge. Small objects, clutter, reflections, transparent materials, stacking and arbitrary meshes are unresolved. Estimated colors include lighting and shadows. The default density (600 kg/m³), sliding friction (0.8), jaw gains, contact compliance, nominal camera housing geometry and gravity compensation are assumptions. No dynamic identification or photometric calibration was performed.

## Learning boundary

`Env.reset/step/observe` use absolute (2, 7) arrays, left then right, six joint radians and normalized opening (1 open). One jaw slide travels 47.5 mm. Observations include simulation seconds, native q, 16 generalized robot velocities (six radians/s and two slides in m/s per side), TCP positions, object poses (xyz, wxyz) and contact count. `Physics` parameterizes a fresh model. `tracking_error(factory, params, reference)` replays absolute actions at integer multiples of the physics timestep and returns per-joint and opening RMSE against timestamped measurements from the same initial state.

```bash
python - "$RUN" <<'PY'
import sys
from pathlib import Path
from yam_r2s.pipeline import load_env
from yam_r2s.learning import rollout, save_demo, transitions

def close_jaws(obs):
    goal = obs["q"].copy()
    goal[:, 6] = 0.1
    return goal

run = sys.argv[1]
env = load_env(Path(run) / "result")
demo = rollout(env, close_jaws, steps=5, roles=("top",))
save_demo(Path(run) / "example-demo", demo, str(run), "close_jaws", "test")
obs, action, next_obs = next(transitions(Path(run) / "example-demo"))
print(obs["time_s"], action, next_obs["time_s"])
PY
```

A `Teacher` callable may use privileged state. `policy_teacher` exposes only native q and requested images to a policy. Demos contain T+1 observations, T actions and timestamps. `transitions` excludes privileged state and flattens state/actions into KARMA dataset order (0 open). Keep related scenes, objects and placements together when assigning splits. Rendering creates a new context per view and rollout arrays live in RAM. This is a small-scale evaluation interface. The [PPO trainer](docs/PPO.md) uses a separate privileged observation and action space.

### Teacher corrections in simulation

Run the [two-block handoff test](tests/test_station.py) after setup.

```bash
python -m pytest tests/test_station.py::test_teacher_rescues_stalled_student -q
```

In [`correction_rollout`](yam_r2s/learning.py), the student receives joint state and requested camera arrays. A task-specific detector reads the simulator state. Once it flags a failure, the teacher acts from that same state through the end of the episode. Physics continues uninterrupted. In the test, both blocks remain on the table until the teacher intervenes at 0.30 s. The test checks both objects rise by more than 35 mm and settle after release.

Save a mixed episode with `save_demo(..., student="student_id")`. Its `yam.correction/v1` manifest names both actors, and `teacher_active` records which actions the teacher executed. Use `transitions(folder)` for the full trace and `transitions(folder, teacher_only=True)` for correction examples. A mixed episode with no takeover contributes zero correction examples. A teacher action alone does not establish task success.
