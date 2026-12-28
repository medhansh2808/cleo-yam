# Cléo-YAM development roadmap

Our target is a pair of YAMs that can learn a task from a reconstructed workcell. [Cléo](https://cleo.blog/) motivates the development loop. The coding agent iterates on simulation, teacher behavior, demonstrations and student failures offline. The student eventually runs at control time. [InSpatio-R2S2R](https://github.com/inspatio/InSpatio-R2S2R/tree/4a076bbc238db27791240d719d78ae33aec5048a) provides the calibration implementation and a reference for world checks, simulated data collection and transfer evaluation.

## Current implementation

| Step | YAM implementation | Evidence and limits |
| --- | --- | --- |
| Capture and fit the workcell | [Capture](../yam_r2s/capture.py) records aligned RealSense RGB-D and optional read-only KARMA state. [Calibration](../yam_r2s/calibration.py) uses InSpatio ChArUco and extrinsics with I2RT forward kinematics. | Synthetic board detections, held-out poses and software camera tests. [Physical capture](../LAB.md) is still needed. |
| Build and check the world | [Pipeline](../yam_r2s/pipeline.py) masks the robot, fits a plane and upright boxes, generates MJCF and compares camera views. [Station](../yam_r2s/station.py) simulates contacts with free objects. | [Synthetic evidence](evidence/README.md) includes a camera withheld from reconstruction. Mass, grip and tracking are unmeasured. |
| Generate demonstrations | [Learning interfaces](../yam_r2s/learning.py) separate privileged teacher inputs from student sensors. They save native actions and expose KARMA-ordered transitions. | Local NPZ and JSON artifacts. No LeRobot exporter or trained vision student yet. |
| Collect corrections | A detector can hand a student rollout to the teacher at the current simulated state. The reader can isolate teacher actions. | [Two-arm regression](../tests/test_station.py) uses a scripted hold and recovery. It tests the mechanism only. |

## Current task — two bottles out of four

The [bottle scene](BOTTLES.md) adds an initial marker-free RGB-D fit, a free carton and a configurable two-target scorer. The [PPO teacher](PPO.md) learns grasp and placement parameters for the maroon and orange bottles. Next, test changes in dynamics and starting configurations, then collect camera demonstrations for the student. Keep success evaluation independent of generated reward code.

## Simpler block regression experiments

1. **Define the task and scorer.** Place one free block per arm in separate target regions. Begin with individual arms, then run both. Freeze start poses, goals, timeout, settling interval and evaluation seeds. Require release, stable placement and no support from a gripper. Save drops, timeouts, collisions and partial successes.
2. **Develop the privileged teacher.** Give a coding agent simulator observations, per-attempt traces and the scorer. Let it revise approach, grasp, lift, transport and release using object and TCP poses. Keep the physics, scoring code and evaluation starts fixed. Inspect failed seeds and rerun the regression set after every revision. Measure per-arm and joint success on unseen starts.
3. **Build a replayable dataset.** Save the world revision, seed, controller version, timing and outcome with each episode. Replay the original commands and compare final poses and scores. Export accepted demonstrations with three camera views and 14 joint and opening values at 20 Hz. Match [InSpatio's dataset conventions](https://github.com/inspatio/InSpatio-R2S2R/blob/4a076bbc238db27791240d719d78ae33aec5048a/docs/collect/dataset.md) where compatible. Test camera order and jaw polarity on round trip. Group related layouts and appearance variants into the same split.

These experiments run in simulation without policy training. The two-block test starts with objects already between open fingers. Reaching arbitrary reconstructed objects and placing them at goals remain open tasks.

## Calibration and system identification

Use [passive lab captures](../LAB.md) to compare reprojection error, metric depth, silhouettes and edges on held-out data. Recheck measured object dimensions and base spacing. The [landmark experiment](LANDMARKS.md) is an optional comparison against the ChArUco fit.

Replay recorded joint targets and timestamps with `tracking_error`. Estimate gains, delay, jaw response and contact parameters using separate measurement runs. Compare nominal and fitted models on unseen trajectories. Use measured variation to set randomization ranges. Keep appearance changes separate from dynamics changes so the same actions can be evaluated under different rendering conditions.

## Student and feedback loops

- **Initial training, later.** Train a behavior-cloning student on accepted simulated demonstrations. Supply camera images and proprioception only. Compare with the privileged teacher on the same held-out tasks and report success counts, latency and failure types.
- **Simulation loop.** Identify student failures on development layouts. Collect teacher recoveries with `correction_rollout`, score them and add accepted teacher transitions to the training set. Retrain and compare on frozen evaluation layouts. Keep assisted scores separate from unassisted student scores.
- **Real loop, after separate authorization.** Start with recorded observations and shadow predictions. Check timing, units, bounds and stale inputs before supervised evaluation through KARMA. Compare expected and observed trajectories, reconstruct failure cases, revise the simulator and repeat the simulation loop. Report known layouts, changed lighting and unseen objects separately, including interventions.

The optional PyTorch regression test runs two short CPU updates. Setup and reconstruction do not train. No robot commands are sent.
