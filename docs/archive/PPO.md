# Train the two-bottle PPO teacher

[Simulation replay](https://raw.githubusercontent.com/medhansh2808/yam-real2sim2real-rl/main/docs/evidence/packing.mp4) · [Training metrics](../evidence/packing-metrics.jsonl) · [100 test episodes](../evidence/packing-test.json)

The left arm packs the maroon bottle, then the right packs the orange one. The other two bottles stay on the table. The teacher can see object poses in the [reconstructed scene](BOTTLES.md). It is intended for simulation and future synthetic data generation. A camera-based student is a separate training stage.

## Launch

Run from the project root on Linux x86-64. Setup uses Git and uv. If uv is missing, it bootstraps uv with Python 3 and venv under .cache. The CUDA install downloads several GB. The training command needs neither cameras nor a display.

```bash
bash setup_rl.sh cu128
source activate.sh
python -u -m yam_r2s.legacy.train --device cuda --run runs/pack01 \
  --workers 8 --updates 30 --batch 24 --eval-every 3 --eval-episodes 8
```

Use a fresh run directory. The CUDA path checks for a visible GPU. CPU workers run independent MuJoCo scenes. The parent process runs batched policy inference and PPO optimization on the specified device. Physics accounts for most of the work, so low GPU utilization is expected. Reduce workers on smaller machines. Running the base setup again removes optional PyTorch dependencies. Rerun setup_rl.sh in that case.

Each batch contains complete episodes. The first log is the untrained mean policy on the validation layouts. Training metrics reflect exploratory actions. Validation uses deterministic mean actions on the same fixed layouts throughout the run. Look for `successes`, `both_lifted` and `outcomes`. The directory includes config.json, metrics.jsonl, best_episodes.json, best.pt and latest.pt. The latest checkpoint is replaced atomically after every completed update. Best is selected by validation success rate with mean return as a tiebreaker.

To resume from the last complete update, specify the run directory. The checkpoint restores the model, optimizer, layout, seed, batch and validation settings. An optional `--updates` sets a new total. Use the same worker count and device for repeatability.

```bash
source activate.sh
python -u -m yam_r2s.legacy.train --device cuda --resume runs/pack01 --workers 8
```

## Evaluate and watch

The evaluation command uses a separate deterministic seed range. Use a new filename for each report. The replay command runs the policy on CPU at the nominal captured layout and renders a 20 Hz MP4. Pass a trial seed from the report with `--seed` for a jittered layout. Small CPU versus GPU differences can affect contact outcomes. Use `--camera left_wrist` or `--camera right_wrist` for other views. Rendering requires EGL or software OpenGL.

```bash
source activate.sh
python -m yam_r2s.legacy.train --device cuda --evaluate runs/pack01/best.pt \
  --episodes 100 --workers 8 --report runs/pack01/test.json
python -m yam_r2s.legacy.replay runs/pack01/best.pt runs/pack01/nominal.mp4
```

## Learned actions and physics

[The policy](../../yam_r2s/training/ppo.py) has separate actor and critic networks with two 64-unit tanh layers and phase-specific outputs. Each episode has up to four policy decisions. Inputs include phase, object displacements and up axes, gripper-to-target offsets, openings and grasp parameters. A diagonal Gaussian produces four latent actions per decision. A tanh transform bounds the actions. PPO uses the latent probability ratio, clipping at 0.2, GAE with gamma 0.99 and lambda 0.95 per decision, and up to eight epochs with a KL cutoff.

| Decision for each arm | PPO chooses | Controller supplies |
| --- | --- | --- |
| Pick | Grasp depth, lateral correction, height and jaw closure | Approach, close and lift 200 mm |
| Transfer | XY offset in the moving carton, release height and transfer duration | Carry, lower, open, withdraw and return home |

The [motion primitives](../../yam_r2s/simulation/packing.py) use YAM inverse kinematics and interpolate joint commands at 20 Hz. All object motion after reset comes from MuJoCo contact dynamics. There are no demonstrations or scripted successful actions in the optimizer. The arm order, grasp orientation, approach and motion sequence are programmed. This is a task-specific teacher with strong geometric priors.

Reward includes pinch, lift, upright carry, placement, proximity to separated locations inside the carton, and a bonus for pair success. There are penalties for disturbed distractors and failed episodes. The separate [placement evaluator](../../yam_r2s/simulation/bottles.py) requires release, upright placement, carton floor support, clearance and 0.5 s of stability. Each target must also have both fingertip contacts at close and after a lift above 135 mm. Final distractor motion over 50 mm or an up-axis dot product below 0.95 disqualifies success. A shared carton remains free to move. Falls below the table and unreachable targets end the episode. Numerical failures abort the run.

## CPU reference experiment

The reference run used seed 42, PyTorch 2.8.0 CPU and MuJoCo 3.17.0. Each episode independently varied the four bottles and carton by up to 12 mm along each table axis. The estimated starting arm pose, object identities, appearances, masses and friction stayed fixed. The only randomized factors were the ten XY coordinates.

```bash
bash setup_rl.sh cpu
source activate.sh
python -m yam_r2s.legacy.train --device cpu --run runs/reference --workers 8 \
  --updates 12 --batch 24 --eval-every 3 --eval-episodes 8 --seed 42
python -m yam_r2s.legacy.train --device cpu --evaluate runs/reference/best.pt \
  --workers 8 --episodes 100 --report runs/reference/test.json
```

The untrained mean policy lifted both targets in 8/8 validation episodes and completed 0/8 placements of the pair. After 288 training episodes, the selected update 12 completed 8/8 validation layouts and 100/100 reserved simulation layouts. The exploratory final training batch completed 15/24. These results cover small translations in a single reconstructed scene with privileged observations. They provide no evidence of camera-only performance, transfer, or robustness to different dynamics.

## Replacement bottles and robustness tests

Start a new run from an existing fixed-layout teacher. The old checkpoint remains intact. The new actor and critic append 12 privileged inputs for carton yaw, bottle dimensions, mass and friction. Their new input weights start at zero. The optimizer starts fresh.

```bash
source activate.sh
python -u -m yam_r2s.legacy.train --run runs/pack02 --domain mixed \
  --init-from runs/pack01/best.pt --device cuda --workers 8 \
  --batch 48 --updates 60 --eval-every 5 --eval-episodes 32
```

Each randomized episode rebuilds the collision geometry and inertia of all four objects. The body names identify slots. The left arm still handles the maroon slot and the right handles the orange slot. The two distractor slots also receive replacements. The teacher always knows which two to move. Each arm tries the original 100 mm approach first and shortens the distance if the waypoint violates reach or joint limits.

| Domain | Bottle profiles | XY range per object and carton | Carton yaw offset | Bottle mass | Sliding friction |
| --- | --- | --- | --- | --- | --- |
| fixed | Original four | Saved jitter, default ±12 mm | 0 | Original | 0.8 |
| mixed | Original tall profiles plus straight, flask, thermos and sport | ±50 mm | ±15° | 25–75 g | 0.55–1.15 |
| novel | Held-out tapered and stepped profiles | ±50 mm | ±15° | 25–75 g | 0.55–1.15 |
| wide | Same families as mixed | ±100 mm | ±30° | 25–120 g | 0.35–1.15 |

These are proposed ranges for simulation. Each randomized slot independently samples its family with replacement, scales height by 0.92–1.10 and diameter by 0.88–1.06. Carton mass varies from 105 to 210 g. The sampler rejects unsupported footprints and initial overlaps before motion, so actual positions are constrained by the table and surrounding objects. Execution failures remain in the results. Randomized domains use the table above instead of the fixed-domain jitter setting. Only fixed and mixed can train. The camera views, starting arm poses and programmed motion phases remain fixed. This experiment does not test recognition, liquids, arbitrary mesh objects or hardware performance.

Compare the old and new checkpoints on matching cases (same training seed and source layout). Use a fresh test block after tuning. Reports contain the seed, actual physical parameters, sampled actions, outcomes and counts per target family. Per-family placement is a final contact diagnostic. The full success flag also requires both lifts and stability.

```bash
for run in pack01 pack02; do
  for domain in fixed mixed novel wide; do
    python -m yam_r2s.legacy.train --evaluate "runs/$run/best.pt" --device cuda \
      --domain "$domain" --workers 8 --episodes 100 --test-set 2 \
      --report "runs/$run/$domain-2.json"
  done
done
```

Inspect a failure with `python -m yam_r2s.legacy.replay runs/pack02/best.pt failure.mp4 --domain wide --seed SEED`, substituting the exact integer from that trial. Report files are never overwritten. New families can be added in [domains.py](../../yam_r2s/simulation/domains.py) as stacks of sections with end height, bottom radius and top radius in millimetres. Keep the held-out bank separate from training.

### CPU pilot

[Recorded summaries and seeds](../evidence/robustness.json) compare the local 12-update reference teacher with six additional mixed-domain updates (seed 42, batch 16, eight workers, validation every two updates on eight cases). Completion rose from 13/24 to 18/24 on matching mixed cases. The new teacher completed 17/24 novel cases. On wide cases it completed 8/24 before the approach change and 13/24 on the same cases afterward. On a fresh wide block (test set 1) it completed 13/24. Five episodes had falls, five disturbed distractors and one missed a lift. These small development samples are independent of results from the lab GPU.
