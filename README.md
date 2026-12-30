# YAM Real2Sim2Real RL

Two I2RT YAM arms pack a maroon bottle and an orange bottle into a carton. We trained the controller in MuJoCo on one RTX 4090 with zero task-specific human demonstrations.

<p align="center">
  <a href="https://github.com/medhansh2808/yam-real2sim2real-rl/releases/download/demos-v1/sim-to-real.mp4"><img src="docs/media/sim-to-real.jpg" width="420" alt="Overhead comparison of the simulated and physical workcells"></a>
</p>

**[Watch the comparison](https://github.com/medhansh2808/yam-real2sim2real-rl/releases/download/demos-v1/sim-to-real.mp4)** · The upper view shows a scripted MuJoCo replay of the task. The lower view shows the physical arms. The edit compares the workcells and motion visually.

| [15 teacher rollouts](https://github.com/medhansh2808/yam-real2sim2real-rl/releases/download/demos-v1/teacher.mp4) | [Real camera views](https://github.com/medhansh2808/yam-real2sim2real-rl/releases/download/demos-v1/wrist.mp4) | [Six hardware trials](https://github.com/medhansh2808/yam-real2sim2real-rl/releases/download/demos-v1/trials.mp4) |
|---|---|---|
| ![Selected simulated successes](docs/media/teacher.jpg) | ![Overhead and wrist cameras](docs/media/wrist.jpg) | ![Physical trials](docs/media/trials.jpg) |

## How it works

1. **Reconstruct the workcell.** Fit the arm bases, camera poses, bottles and carton from RealSense captures and measurements. The [station model](examples/station05/station.json) uses the measured scene as a reference for rendering and physical contacts.
2. **Train the teacher.** A controller sequences the approach, grasp, lift and placement. PPO learns corrections using privileged simulator state. Bottle positions vary across trials while the carton starts at a fixed location and moves under contact.
3. **Train the student.** A recurrent policy uses overhead and wrist observations plus robot state. It imitates the teacher, collects corrections on its own trajectories with DAgger, then fine-tunes with PPO. The initial visual estimate anchors the motion through occlusions.

## Train in simulation

Use Linux x86-64 with Bash, uv and a working OpenGL backend. The CUDA setup targets an NVIDIA training machine. For CPU tests, use `bash setup_rl.sh cpu`.

```bash
git clone https://github.com/medhansh2808/yam-real2sim2real-rl.git
cd yam-real2sim2real-rl
bash setup_rl.sh cu128
source activate.sh
python -m pytest tests -q
```

Run these stages in order from the repository root. The first stage produces the teacher checkpoint required by the second.

```bash
DEVICE=cuda WORKERS=6 bash train_pack04.sh teacher
DEVICE=cuda WORKERS=6 bash train_pack05.sh
```

| Guide | Output |
|---|---|
| [Teacher training and demo export](docs/PACK04.md) | `runs/pack04/best.pt` |
| [Visual student, calibration and evaluation](docs/PACK05.md) | `runs/pack05-calibrated/best.pt` |
| [Lab capture](docs/LAB.md) | RGB-D frames and camera profiles |
| [Reconstruction and validation](docs/RECONSTRUCTION.md) | MuJoCo scenes, renders and alignment metrics |

## Evaluation

The calibrated student packed both bottles in **64/64** simulated trials on the lab layout and **64/64** on the wider position distribution. These counts come from one training run. The [hardware videos](https://github.com/medhansh2808/yam-real2sim2real-rl/releases/tag/demos-v1) show selected trials. A physical success rate would require a complete trial log.

The controller assumes the two known bottles and a carton near its fitted starting position. Moving the carton during execution can invalidate the initial estimate. The training commands reproduce the simulation workflow. Hardware deployment also requires a calibrated rig and a compatible KARMA adapter.

## Credits

[Cléo](https://cleo.blog/) inspired the teacher–student development workflow. The station uses I2RT robot assets and KARMA camera and state interfaces. Ora's [measurement notes](https://github.com/Dimios45/ora-rl/tree/f9ebb3dd7645fe109f034e9c8078a1756085800b) supplied geometry priors. [Sahil's workcell reconstruction](https://github.com/sahilapage/yam-real2sim2real) informed the marker-free fit. [InSpatio-R2S2R](https://github.com/inspatio/InSpatio-R2S2R) supplies calibration and silhouette utilities for the RGB-D reconstruction tools. See [component sources and revisions](docs/RECONSTRUCTION.md#what-was-reused) and [earlier experiments](docs/archive/).
