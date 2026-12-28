# Train the fixed-scene vision student

Use the existing lab PyTorch installation and pack02 checkpoint. The collector
loads the teacher's weights and fits its privileged input shape, then forces
the fixed domain. Replacements, scale and dynamics sampling, and palette
variation are disabled. Bottle and carton XY positions jitter by ±12 mm.
The four bottles retain the existing ORA-derived dimensions and approximate
collision profiles. The maroon and orange palettes use Dimios's home-fit hex
values. The two PET bottles retain their fixed label and cap colors. The
rendered bottles use Cléo-YAM geometry and materials.

```bash
cd ~/cleo/cleo-yam
source activate.sh
python -m yam_r2s.student collect runs/pack02/best.pt data/student-fixed --episodes 100
python -m yam_r2s.student train data/student-fixed runs/student-fixed/best.pt --epochs 40 --device cuda
python -m yam_r2s.student eval runs/student-fixed/best.pt --episodes 30 --device cuda
```

Use new paths for collection and training. Collection uses EGL and saves only
successful episodes. The collector aborts if it cannot obtain the requested
count within four times that many trials. The uncompressed images use about
1.8 GB for 100 episodes. The checkpoint is selected by episode-held-out
action error. Closed-loop evaluation uses a separate seed range and reports
full packing success in MuJoCo. Record that result before scaling collection.

The student is a CNN with a regression head. It receives overhead, left-wrist
and right-wrist RGB resized to 80 × 80, fourteen native joint and opening
values and normalized elapsed time from a known episode start. It predicts
five joint-target steps and takes the next images after those steps execute.
The student sees no simulator object poses. Checkpoints require the same
camera order, preprocessing, jaw convention and 20 Hz action timing. A real
camera adapter, recording-based checks and deployment evaluation are future
work.

## RGB-guided student with motion primitives

Use this entry point for the fixed four-bottle task when direct joint imitation
misses grasps. The student re-observes the overhead RGB frame before each
pick and transfer. It matches cap and carton-rim templates calibrated from
the nominal simulated scene, projects those pixels to the known heights, and
passes the estimated XY coordinates to the existing IK controller. Carton
yaw is fixed to the fitted layout. The student fits per-phase motion parameters
by taking the median of successful fixed-scene pack02 episodes. It uses
simulator object poses only for the teacher and evaluator.

```bash
source activate.sh
python -m yam_r2s.visual_packing distill runs/pack02/best.pt runs/student-vision/skill.json \
  --device cuda --episodes 8
python -m yam_r2s.visual_packing eval runs/student-vision/skill.json \
  --episodes 30 --test-set 1 --video-dir runs/student-vision/videos
```

The CUDA option runs teacher inference and the median fit on the GPU.
Rollouts and RGB template matching use CPU and MuJoCo rendering. Evaluation
records the first three trials and verifies that replay reaches the same final
configuration. It uses different layout seeds from distillation and preserves
the original dimensions and palette. Template matching assumes calibrated
camera geometry, known shapes and largely unchanged appearance. Real
camera matching and hardware transfer have yet to be measured.
