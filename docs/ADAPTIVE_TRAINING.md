# Train the Pack03 teacher and vision student

## Start both jobs

Run these commands on the lab machine. The launcher uses the existing virtual environment and simulated cameras. It trains the teacher first, evaluates its best checkpoint and then starts the student with a private copy of that teacher.

```bash
cd /home/sra/cleo/cleo-yam
bash train_adaptive.sh all
```

To leave it running after disconnecting, start the same pipeline in a detached tmux session. Choose one launch method.

```bash
cd /home/sra/cleo/cleo-yam
tmux new-session -d -s cleo-pack03 -c "$PWD" 'bash train_adaptive.sh all'
```

Monitor the job from a second terminal. The student log appears after the teacher's tests.

```bash
cd /home/sra/cleo/cleo-yam
tail -F runs/pack03.log runs/pack03-student.log
```

The first log line reports the device. The default is CUDA when PyTorch detects it, otherwise CPU. MuJoCo physics uses CPU workers either way. EGL handles the cameras. Software rendering and CPU vision training can be slow. To require a GPU, use `DEVICE=cuda bash train_adaptive.sh all`. To reduce worker memory or CPU contention, use `WORKERS=3 bash train_adaptive.sh all`.

## Run separately or resume

Run the following commands in order if you want to inspect the teacher before starting the student.

```bash
cd /home/sra/cleo/cleo-yam
bash train_adaptive.sh teacher
bash train_adaptive.sh student
```

Rerun the same command after an interruption. The run directory contains the saved configuration, optimizer, curriculum level, recent failures and last completed update. The interrupted update runs again. A finished stage is skipped. The student keeps its own teacher snapshot. The in-memory imitation replay pool starts empty on restart, so a resumed run can differ from an uninterrupted run.

Use a new root when changing training settings. Existing directories reuse their saved settings. This example runs a **small pipeline check** in a separate temporary directory. Its scores have no value as a performance benchmark.

```bash
cd /home/sra/cleo/cleo-yam
CHECK=$(mktemp -d /tmp/cleo-check.XXXXXX)
RUN_ROOT="$CHECK" WORKERS=2 bash train_adaptive.sh all \
  --updates 3 --batch 2 --epochs 1 --minibatch 8 --bc 1 --dagger 1 --rl 1 \
  --validation 1 --eval-every 2 --episodes 1
```

## What runs by default

| Stage | Updates | Episodes per update | How the policy learns |
| --- | ---: | ---: | --- |
| Teacher PPO | 240 | 32 | Sample residual commands, simulate contacts and optimize the actor and privileged critic |
| Student behaviour cloning | 80 | 8 | The teacher drives while the student predicts its corrections and object poses |
| Student DAgger | 40 | 8 | The student drives and the teacher labels the states it visits, including failures |
| Student PPO | 30 | 8 | Fine-tune the vision policy on task reward with a decreasing imitation penalty |

The teacher collects 7,680 training episodes and the student collects 1,200. Each stage validates on the first update, every ten updates, at training mode changes and at the end. Validation uses the same 36 teacher or 12 student layouts spread across mixed, wider and cluttered cases. The winner has the highest complete-task success rate, with mean return breaking ties. Each winner runs on 64 mixed and 64 previously unseen-shape test cases. These defaults are starting settings for experiments.

The teacher uses five optimization epochs and minibatches of 256 decisions. The student uses three epochs and minibatches of eight six-decision sequences. A KL limit can end PPO optimization early. Student training holds a bounded replay pool of up to 192 windows in RAM. It streams current RGB frames from workers and does not write a demonstration dataset. For less GPU memory, start the student with `bash train_adaptive.sh student --minibatch 4` in a fresh student directory. For less host memory, lower `--batch`, `--replay` and `WORKERS`.

## Changes in Pack03

### Teacher and controller

- [The controller](../yam_r2s/adaptive_env.py) requests a fresh command at least every four 20 Hz control ticks. The original four decisions become roughly 100 per episode. It retains the left-then-right assignment and a nominal sequence of approach, reach, close, lift, carry, lower, open, retreat and home.
- The seven action components adjust XYZ, wrist yaw, gripper opening, motion speed and a retry request. Their effect depends on the current stage. The grasp approach can move sideways, higher or closer to the target. Horizontal IK compensates for wrist rotation. A retry request above 0.5 at the end of closing restarts the approach once per arm. Settling ticks hold position.
- [The teacher actor](../yam_r2s/adaptive_policy.py) uses relative object positions, dimensions, orientations, velocities, gripper state, contacts and previous commands. A shared object encoder and attention let the active target incorporate surrounding objects. Exact masses and friction coefficients go to the critic. The teacher uses simulator poses to supply the controller's geometric reference.
- Training rewards progress, fingertip contact, upright carrying, gentle release, settled placement and task completion. It penalizes loss of clearance, distractor movement, excessive contact force, abrupt changes in commands and failures. Two-bottle evaluation retains the original lift, placement, distractor and half-second stability checks.
- [The curriculum](../yam_r2s/train_adaptive.py) begins with single-arm practice and the original pair, adds varied shapes and dynamics, then broader layouts, clutter and disturbances. Four updates averaging at least 85% training success advance difficulty early. A scheduled minimum level reserves the second half of training for the full mixture. Some new layouts share target and carton poses but move the distractors. Other draws revisit failed seeds with fresh actions. Single-arm practice never counts toward validation.
- Recovery episodes apply a brief lateral force to the active bottle during the approach. Wider training scenes reach ±75 mm and ±22° carton rotation. The ±100 mm, ±30° wide test and the tapered and stepped novel bottle families stay outside training. All positions are subject to the table and non-overlap constraints.

### Student

- [Rendering](../yam_r2s/adaptive_views.py) uses a full 320 × 240 overhead frame and both 160 × 120 wrist views. Every randomized scene gets its own renderer. Training varies camera pose, focal length, principal point, lighting, cast shadows, table and bottle textures, surface colours, background, image grain, blur, partial occlusion and wrist dropout.
- A spatial overhead CNN predicts the XY coordinates of both bottles and the carton, plus carton yaw. The old fixed crop and ±30 mm output limit are removed. Both wrist views share a second encoder. A 256-unit GRU combines all three views with joint positions, velocities, current arm, stage, progress, retry state and previous action. Auxiliary losses teach target velocity and two-finger contact.
- [Rollouts](../yam_r2s/adaptive_rollout.py) retain recurrent state across decisions and reset it for each new episode. During student control the controller receives **predicted** geometry and motion corrections. Simulator labels supervise learning and evaluation. The student needs no teacher at evaluation time.
- PPO freezes the overhead encoder and geometric prediction head, keeping the deterministic geometry input fixed during likelihood-ratio updates. The wrist encoder, GRU, motion head and privileged critic continue training. If approach errors remain high, inspect imitation and DAgger before extending PPO.

## Check for replay-like behaviour

Evaluate the teacher against a zero-correction controller and the mean correction for each arm and stage. The mean is estimated on validation cases. All variants retain the same underlying pose source and use matching evaluation seeds.

```bash
cd /home/sra/cleo/cleo-yam
source activate.sh
python -u -m yam_r2s.train_adaptive evaluate \
  --checkpoint runs/pack03/best.pt --report runs/pack03/benchmark-1.json \
  --domains fixed mixed spread clutter novel wide dynamics joints recovery \
  --variants policy mean zero --episodes 50 --workers 6 --test-set 1
```

Check how much the student depends on each camera group. Shuffling exchanges frames between active episodes when at least two scenes remain in a worker batch. Use several workers.

```bash
cd /home/sra/cleo/cleo-yam
source activate.sh
python -u -m yam_r2s.train_adaptive evaluate \
  --checkpoint runs/pack03-student/best.pt --report runs/pack03-student/benchmark-1.json \
  --domains mixed clutter novel camera recovery \
  --variants policy mean zero shuffle-top shuffle-wrists --episodes 20 --workers 6 --test-set 1
```

The report matches episodes by seed. For each alternative, `paired.policy_only` counts cases where only the learned policy succeeded, `variant_only` counts the reverse, and `same_outcome` counts matching successes or failures. Compare success, both lifts, distractor disturbance, retry count, peak force and student approach error. A small gap from the mean-action baseline suggests the learned corrections add little on that distribution. Compare mixed and clutter cases with the same seed to inspect obstacle sensitivity. Compare spread and recovery to inspect disturbance handling. Use a new report name and test-set number after tuning. Test block 0 is used by the automatic final tests.

## Files to inspect

Each run writes `config.json`, `metrics.jsonl`, `latest.pt`, `best.pt` and `test.json` under `runs/pack03/` or `runs/pack03-student/`. The student's `teacher.pt` is its frozen source checkpoint. Check `validation.success_rate` in the metrics log. During behaviour cloning the training success rate belongs to the teacher. Student validation always uses the student.

The test report includes episode seeds, outcomes, motion traces and placement diagnostics. Each trace row contains the arm/stage index followed by seven normalized action components. Indices 0–8 use the left arm, and 9–17 use the right arm.

Pack03 uses a new checkpoint format. The previous Pack02 training scripts and artifacts remain available. The new code trains entirely in simulation from the existing scene file. No physical measurements or robot connection are needed. The benchmark measures simulated generalization within this two-target task. It does not establish hardware readiness.
