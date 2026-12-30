# Pack05 two-bottle vision student

## Run on OMEN

Use the existing Cléo training environment and the Pack04 teacher at runs/pack04/best.pt. The launcher has no robot interface.

```bash
cd ~/cleo/cleo-yam
git pull --ff-only
tmux new-session -d -s pack05 -c "$PWD" 'DEVICE=cuda WORKERS=6 bash train_pack05.sh'
tail -F runs/pack05-student.log
```

Repeat the same launcher after interruption. Perception training restarts if interrupted before its completion marker. Student training resumes the last completed update, with an empty replay buffer. Use a new RUN_DIR to change settings. The teacher is copied and evaluated on twelve two-bottle scenes. The launcher stops if fewer than ten pass. This is a sanity check for distillation.

## Training

- The scene retains the original maroon and orange geometry, dynamic carton, contact physics and horizontal high grasp. The two unused teacher slots have no collision or visual geometry. Their inertial bodies keep indexing compatible with the frozen teacher.
- The texture atlas contains eight small crops from the December 28 empty and December 30 occupied captures. The empty view includes a carton, so wall, table and carton are sampled separately. MuJoCo segmentation controls texture blending. Segmentation never enters the student's inputs. Training varies lights, shadows, camera pose, colour gain, grain, blur and compression.
- Perception pretraining uses 4,096 synthetic static views, 24 epochs and 256 validation views. Bottle positions vary up to 50 mm subject to the table edge. The carton moves up to 25 mm during this stage only. Negative views omit individual objects or all three from rendering. The detector predicts three spatial distributions with an extra absent category. The nominal overhead calibration projects their expectations onto fixed height planes for upright objects. Yaw is the fitted carton yaw. The best validation detector is saved in perception.pt.
- The probe shifts each object independently by 30 mm along Y. Inspect probe.json for the predicted shifts, other objects' movement and black-frame response. A useful model should track the shifted object and leave the others stable. These diagnostics are separate from physical calibration.
- The manipulation stage keeps the detector frozen. Behaviour cloning runs for 80 updates, DAgger for 40, PPO for 30. The student controller takes its reference from the initial RGB estimate, avoiding position jumps during occlusion. Current overhead and wrist features, wrist-to-target XY predictions, detector outputs, presence scores and proprioception enter the GRU at every decision. Wrist offsets have auxiliary supervision from simulator geometry. The robot has no explicit replanning for a displaced carton or pushed bottle.
- Packing starts with the carton fixed at reset and bottles jittered by up to 20 mm. Final tests cover 64 lab and 64 lab_wide (30 mm) rollouts. Evaluation uses the nominal textured renderer. Check test.json for closed-loop success. Training success during cloning belongs to the teacher.

## Check saved real photos on the laptop

After the detector finishes, copy its checkpoint from OMEN. The rest of training can continue.

```bash
cd ~/cleo/cleo-yam
source activate.sh
mkdir -p runs/pack05-photos
scp sra@192.168.0.154:~/cleo/cleo-yam/runs/pack05-student/perception.pt runs/pack05-photos/
python -m yam_r2s.check_pack05 runs/pack05-photos/perception.pt \
  ../cleo-capture/captures/bottles_20261228_171520 \
  ~/Downloads/bottles_20261230_184401
```

Inspect runs/pack05-photos/*.jpg and predictions.json. Crosses represent body or carton centres on the assumed height planes. The 0.5 presence threshold is for visualization. Scores are uncalibrated. These two frames contributed textures, so results are diagnostic only. Neither independent robot-frame error nor physical manipulation has been measured. The simulation controller assumes both objects and carton exist. Deployment would require separate presence, alignment and workspace checks and a Pack05 adapter. Never substitute this checkpoint into an earlier hardware launcher.

## Visual dependence benchmark

```bash
source activate.sh
python -m yam_r2s.train_adaptive evaluate \
  --checkpoint runs/pack05-student/best.pt --report runs/pack05-student/ablation.json \
  --domains lab lab_wide --variants policy zero shuffle-top shuffle-wrists \
  --episodes 24 --test-set 2 --workers 6
```

Check paired successes and approach error. The zero variant still uses detected geometry and the nominal controller. Shuffling exchanges frames only when at least two episodes remain active.
