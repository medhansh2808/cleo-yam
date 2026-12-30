# Pack04 bottle packing

Run from the repository root after installing the training environment.

```bash
git pull --ff-only
DEVICE=cuda WORKERS=6 bash train_pack04.sh teacher
```

The teacher uses PPO for 240 updates by default. The initial curriculum uses ±5 mm independent XY offsets for all four bottles. Subsequent levels use ±20 mm. Failed training seeds can recur. Validation and test use ±20 mm (`lab`), with a separate ±30 mm test (`lab_wide`). All offsets are relative to the fitted layout in examples/bottles.json. Only initial contact failures are resampled. The carton starts at its original position and yaw and remains free to move through contact.

The original simulated geometry, materials, colours, mass, friction, cameras, lighting and initial arm pose are preserved. These models are estimates. Pack04 disables Pack03 visual augmentation. Simulated appearance may differ from lab images.

The left and right grippers approach maroon and orange horizontally at 250 and 244 mm above the table, respectively, with up to ±6 mm learned reach corrections. The fingers close around the straight cap regions. The normalized closing targets are 0.27 and 0.38 before correction. The teacher and student share the same high-grasp controller. The teacher receives simulator geometry. The student must infer geometry from images.

## Results

Inspect runs/pack04/test.json for all outcomes of the best validation checkpoint. The launcher replays up to three successful lab test action traces in MuJoCo, checking placement again before saving 20 FPS MP4s under runs/pack04/demos. These clips illustrate selected successes only. If none passed, the exporter exits without a video. Rendering requires a working MuJoCo graphics backend.

```bash
bash train_pack04.sh demos --count 5
```

Rerun the same teacher command to resume. Use a fresh RUN_ROOT for different settings. After reviewing the teacher, start the recurrent student separately.

```bash
DEVICE=cuda WORKERS=6 bash train_pack04.sh student
```

The student uses the existing Pack03 imitation, DAgger and PPO architecture. Its checkpoint is under runs/pack04-student. The Pack02 hardware server cannot execute this controller. No physical transfer has been measured.

## Render the two-bottle scene

With the teacher checkpoint in place, install FFmpeg with libx264 and run from the repository root.

```bash
source activate.sh
python -m yam_r2s.teacher_hd --count 3
python -m yam_r2s.teacher_hd --top --count 3
```

The renderer selects successful trials from the same seed sequence for both views. It writes angled videos to `runs/twitter-1080p` and overhead videos to `runs/twitter-top`. Use the full test set for success rates.
