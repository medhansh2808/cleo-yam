# Train the two-bottle PPO teacher

[Simulation replay](https://raw.githubusercontent.com/medhansh2808/cleo-yam/main/docs/evidence/packing.mp4) · [Training metrics](evidence/packing-metrics.jsonl) · [100 test episodes](evidence/packing-test.json)

The left arm packs the maroon bottle, then the right packs the orange one. The other two bottles stay on the table. The teacher can see object poses in the [reconstructed scene](BOTTLES.md). It is intended for simulation and future synthetic data generation. A camera-based student is a separate training stage.

## Launch

Run from the project root on Linux x86-64. Setup uses Git and uv. If uv is missing, it bootstraps uv with Python 3 and venv under .cache. The CUDA install downloads several GB. The training command needs neither cameras nor a display.

```bash
bash setup_rl.sh cu128
source activate.sh
python -u -m yam_r2s.train --device cuda --run runs/pack01 \
  --workers 8 --updates 30 --batch 24 --eval-every 3 --eval-episodes 8
```

Use a fresh run directory. The CUDA path checks for a visible GPU. CPU workers run independent MuJoCo scenes. The parent process runs batched policy inference and PPO optimization on the specified device. Physics accounts for most of the work, so low GPU utilization is expected. Reduce workers on smaller machines. Running the base setup again removes optional PyTorch dependencies. Rerun setup_rl.sh in that case.

Each batch contains complete episodes. The first log is the untrained mean policy on the validation layouts. Training metrics reflect exploratory actions. Validation uses deterministic mean actions on the same fixed layouts throughout the run. Look for `successes`, `both_lifted` and `outcomes`. The directory includes config.json, metrics.jsonl, best_episodes.json, best.pt and latest.pt. The latest checkpoint is replaced atomically after every completed update. Best is selected by validation success rate with mean return as a tiebreaker.

To resume from the last complete update, specify the run directory. The checkpoint restores the model, optimizer, layout, seed, batch and validation settings. An optional `--updates` sets a new total. Use the same worker count and device for repeatability.

```bash
source activate.sh
python -u -m yam_r2s.train --device cuda --resume runs/pack01 --workers 8
```

## Evaluate and watch

The evaluation command uses a separate deterministic seed range. Use a new filename for each report. The replay command runs the policy on CPU at the nominal captured layout and renders a 20 Hz MP4. Pass a trial seed from the report with `--seed` for a jittered layout. Small CPU versus GPU differences can affect contact outcomes. Use `--camera left_wrist` or `--camera right_wrist` for other views. Rendering requires EGL or software OpenGL.

```bash
source activate.sh
python -m yam_r2s.train --device cuda --evaluate runs/pack01/best.pt \
  --episodes 100 --workers 8 --report runs/pack01/test.json
python -m yam_r2s.replay runs/pack01/best.pt runs/pack01/nominal.mp4
```

## Learned actions and physics

[The policy](../yam_r2s/ppo.py) has separate actor and critic networks with two 64-unit tanh layers and phase-specific outputs. Each episode has up to four policy decisions. Inputs include phase, object displacements and up axes, gripper-to-target offsets, openings and grasp parameters. A diagonal Gaussian produces four latent actions per decision. A tanh transform bounds the actions. PPO uses the latent probability ratio, clipping at 0.2, GAE with gamma 0.99 and lambda 0.95 per decision, and up to eight epochs with a KL cutoff.

| Decision for each arm | PPO chooses | Controller supplies |
| --- | --- | --- |
| Pick | Grasp depth, lateral correction, height and jaw closure | Approach, close and lift 200 mm |
| Transfer | XY offset in the moving carton, release height and transfer duration | Carry, lower, open, withdraw and return home |

The [motion primitives](../yam_r2s/packing.py) use YAM inverse kinematics and interpolate joint commands at 20 Hz. All object motion after reset comes from MuJoCo contact dynamics. There are no demonstrations or scripted successful actions in the optimizer. The arm order, grasp orientation, approach and motion sequence are programmed. This is a task-specific teacher with strong geometric priors.

Reward includes pinch, lift, upright carry, placement, proximity to separated locations inside the carton, and a bonus for pair success. There are penalties for disturbed distractors and failed episodes. The separate [placement evaluator](../yam_r2s/bottles.py) requires release, upright placement, carton floor support, clearance and 0.5 s of stability. Each target must also have both fingertip contacts at close and after a lift above 135 mm. Final distractor motion over 50 mm or an up-axis dot product below 0.95 disqualifies success. A shared carton remains free to move. Falls below the table and unreachable targets end the episode. Numerical failures abort the run.

## CPU reference experiment

The reference run used seed 42, PyTorch 2.8.0 CPU and MuJoCo 3.17.0. Each episode independently varied the four bottles and carton by up to 12 mm along each table axis. The estimated starting arm pose, object identities, appearances, masses and friction stayed fixed. The only randomized factors were the ten XY coordinates.

```bash
bash setup_rl.sh cpu
source activate.sh
python -m yam_r2s.train --device cpu --run runs/reference --workers 8 \
  --updates 12 --batch 24 --eval-every 3 --eval-episodes 8 --seed 42
python -m yam_r2s.train --device cpu --evaluate runs/reference/best.pt \
  --workers 8 --episodes 100 --report runs/reference/test.json
```

The untrained mean policy lifted both targets in 8/8 validation episodes and completed 0/8 placements of the pair. After 288 training episodes, the selected update 12 completed 8/8 validation layouts and 100/100 reserved simulation layouts. The exploratory final training batch completed 15/24. These results cover small translations in a single reconstructed scene with privileged observations. They provide no evidence of camera-only performance, transfer, or robustness to different dynamics.
