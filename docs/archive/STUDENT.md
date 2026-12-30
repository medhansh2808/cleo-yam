# Train the fixed-scene vision student

## Three-camera student with teacher corrections

On the training host with the existing CUDA environment and `runs/pack02/best.pt`, run
the following inside a persistent terminal such as tmux.

```bash
git pull --ff-only
bash scripts/legacy/train_student.sh
```

The launcher activates the project environment. Monitor with
`tail -f runs/pack02-student-v2.log`. The main run uses about
2.4 GB for saved examples. Allow 3 GB of free disk or more. Training
memory-maps the saved chunks on the host and sends one mini-batch at a
time to CUDA. Existing runs use the same checkpoint and chunk formats. Six MuJoCo
workers simulate contacts and render via EGL. GPU utilization varies during
collection. The parent runs the Pack02 teacher, CNN training and student
inference on CUDA. Set `WORKERS=4` if needed. Running the same command after
interruption reuses completed 64-episode chunks and resumes from the last
completed training round. An interrupted fit restarts that round's optimization.
Use a new path like `bash scripts/legacy/train_student.sh runs/second-skill` for a new run.

1. Collect 5,000 successful simulated Pack02 episodes, aborting if the
   teacher cannot supply that many within 20,000 attempts. All four bottles
   keep their fixed appearance and geometry, including when the teacher was
   trained in the mixed domain. Positions vary by ±12 mm per axis.
2. Train the CNN for 20 epochs. At each of four decisions it predicts the
   active bottle or carton XY offset from a fixed layout anchor and four bounded
   parameters for the existing grasp or transfer primitive. Its overhead crop
   covers the cap or carton, selected from the nominal calibration. The shared
   encoder processes that crop and both full wrist views at 96 × 96. The motion
   head also sees joint and jaw state and the last grasp action during transfers.
   Exposure augmentation scales all channels of a view together.
3. Run four DAgger rounds. The student controls 512 fresh episodes per round.
   Pack02 labels the states the student actually visits. Simulation supplies
   target XY labels. Keep failures and give their labels twice the training
   weight. Fit six epochs on all accumulated examples each round. Teacher
   suggestions can still fail. The controller has no retry or mid-motion recovery.
4. Evaluate each round with the same 100 validation layouts and the existing
   contact, lift, stability and distractor checks. Select by full task success,
   breaking ties by mean return. Run the winner on 500 separate test layouts.
   Evaluation uses student predictions for every motion. The evaluator uses
   simulator poses to report position error and success.

`runs/pack02-student-v2/` holds `config.json`, the teacher weights, data chunks,
`latest.pt` with optimizer state, `best.pt`, `validation-*.json` and `test.json`.
The reports include per-trial outcomes and predicted commands. For a further
independent simulation test use a new block and output file.

```bash
source activate.sh
RUN=runs/pack02-student-v2
python -m yam_r2s.train_skill --evaluate "$RUN/best.pt" --device cuda \
  --workers 6 --episodes 200 --test-set 1 --report "$RUN/test-1.json"
```

This model assumes known camera mounting, fixed starting configuration,
carton yaw and nearby objects. It does not detect a missing target or verify
camera alignment. It learns fresh XY estimates from images without the old
rim template. The saved policy is simulation-only. Before considering physical
use, check synchronized recorded views and measured robot state, calibration,
absent-target handling, dynamics and command limits. A simulator score alone
does not validate hardware transfer.

## Check the trained checkpoint on lab recordings

On the machine with the December capture folders, use the selected
`runs/pack02-student-v2/best.pt` from the training host. The check runs entirely offline
on CPU. It uses the same overhead crop and position head as simulation.
The wrist files are checked for profile consistency. Their images and the
motion head are outside the scope of this diagnostic.

```bash
source activate.sh
CAP=../cleo-capture/captures
python -m yam_r2s.check_recording runs/pack02-student-v2/best.pt \
  "$CAP/bottles_20261228_171034" "$CAP/bottles_20261228_171520"
```

For these recordings, look for depth evidence near the bottle predictions in
the full scene and zero tall-object points in the empty control. The position
head always emits coordinates. The depth check is a diagnostic and is separate
from the runtime policy. A shifted calibration, an occlusion, or a different
tall object can invalidate its interpretation. Compare XY predictions against
independently measured positions on fresh recordings to assess accuracy.

The next lab step is to collect matching images and measured arm state from an
existing read-only state stream. Confirm wrist serials and mounts, rectify the
wrist views for the training intrinsics, and verify the table-to-base transforms.
See [static capture and telemetry options](../LAB.md). Use observations from
the actual pick and transfer phases to check the full policy in shadow mode
before preparing a supervised motion trial. The static December pair lacks the
measured arm state and transfer observations for that check.

## Earlier direct joint imitation baseline

Use the existing lab PyTorch installation and pack02 checkpoint. The collector
loads the teacher's weights and fits its privileged input shape, then forces
the fixed domain. Replacements, scale and dynamics sampling, and palette
variation are disabled. Bottle and carton XY positions jitter by ±12 mm.
The four bottles retain the existing ORA-derived dimensions and approximate
collision profiles. The maroon and orange palettes use Dimios's home-fit hex
values. The two PET bottles retain their fixed label and cap colors. The
rendered bottles use YAM Real2Sim2Real geometry and materials.

```bash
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

## YAMBOX rehearsal and static shadow check

Run `bash scripts/legacy/setup_yambox.sh` once from the standalone checkout, then
`source activate.sh`. Copy the selected student checkpoint from the training host to
`runs/pack02-student-v2/best.pt`. Use a fresh output folder for each run.

```bash
CKPT=runs/pack02-student-v2/best.pt
python -m yam_r2s.yambox "$CKPT" "runs/rehearse-$(date +%s)" --rehearse 3
```

The KARMA client sends JPEGs and native state over loopback HTTP. The server
simulates one whole skill phase per request and returns its 20 Hz targets.
A second MuJoCo scene replays those targets and verifies joint and object
positions after every phase. This tests serialization and simulation parity.
It excludes real controller latency, rate limiting and physical tracking.

For the stationary lab check, supply SDK serial numbers in top, left wrist,
right wrist order. Check the physical wrist assignment before interpreting the result.

```bash
python -m yam_r2s.yambox "$CKPT" "runs/check-$(date +%s)" --cameras "$TOP" "$LEFT" "$RIGHT"
```

Camera-only mode reads 640×480 RGB-D sequentially. Adding `--session "$SESSION"`
uses simultaneous streams and passive subscriptions to existing KARMA state
publishers. The report includes first-pick predictions only with measured
state and depth support for both targets. A tall object can trigger the depth
check regardless of identity. Review the saved capture and report.json.
Use `--recording PATH_TO_CAPTURE` to rerun the static check offline.
The yambox observation commands above are read-only. Their rehearsal server runs inside simulation.

### Video recording

For a stationary preview with the arms powered off, use the three SDK serials
in top, left wrist, right wrist order. The preview opens all three RGB cameras
through KARMA once, samples their latest views at 30 Hz and runs the overhead
position head. It saves one MP4 per view and a frames.jsonl timeline in videos/.
The frames share a sampling tick. Exposures may differ. Reader counts and
elapsed times help diagnose repeated frames or slow sampling. The report
counts distinct reader frames per camera. Every sixth tick also saves three
JPEGs under videos/jpeg at a nominal 5 Hz. This approximates the reference
server's six-action request interval at 30 Hz. It does not measure actual
HTTP request timing. Simulation videos follow the trained 20 Hz controller.

```bash
python -m yam_r2s.yambox "$CKPT" "runs/preview-$(date +%s)" \
  --cameras "$TOP" "$LEFT" "$RIGHT" --preview-seconds 15
python -m yam_r2s.yambox "$CKPT" "runs/rehearse-$(date +%s)" --rehearse 1 --video
```

Rehearsal saves videos/trial-NNN/ with all three simulated views, simulated
time, measured simulation state and requested joint targets for each control
step. Decision frames use the JPEG observations decoded by the policy client.

For a future physical rollout, use KARMA's built-in rollout recorder. It
shares readers with the policy and records camera videos, state and action
in LeRobot format. The standalone preview requires exclusive camera access.
The rehearsal server is scoped to MuJoCo.

### KARMA timing rehearsal

```bash
python -m yam_r2s.yambox "$CKPT" "runs/karma-$(date +%s)" --rehearse 1 --karma-timing --video
```

This simulation option resamples the existing IK waypoint durations for 30 Hz,
uses six targets per HTTP response with shorter tails at phase boundaries,
and records the three original JPEGs per request in requests/trial-NNN/.
The companion log.jsonl contains the measured simulation state, phase, input
timestamp, decision flag and targets. MP4s use the simulated 30 Hz clock.
The server plans once per phase and queues the targets. Request durations
are wall times. The simulation pauses while waiting for the server, so inspect
max_response_s against the nominal 0.2 s chunk duration. There is no real-time
guarantee. Physical deployment still requires station-specific checks and
validation of the adapter below.

## Experimental Pack02 standalone adapter

This adapter only accepts the original four-phase skill student. Pack03 requires
a separate recurrent controller with velocity inputs and a different action space.
Run from the Cléo checkout after YAMBOX setup with the Pack02 checkpoint above.

- `bash scripts/legacy/student_yambox.sh rehearse` runs the actual loopback client and server
  against a simulated plant at half speed. This is one synthetic case.
- `bash scripts/legacy/student_yambox.sh serve` captures static RGB-D sequentially and serves
  one episode on localhost port 8202. Keep the workcell stationary. The camera
  report lacks measured arm state by design. The server checks this on the
  first three rollout requests, returning the first measured position while
  checking stability. Other scene issues prevent startup. Start within five minutes.
- **Hardware motion** — `bash scripts/legacy/student_yambox.sh rollout` in another terminal
  invokes the installed KARMA CLI after confirmation. Only use after verifying
  calibration, camera roles, CAN mapping, starting pose, clear paths including
  parking, physical stop and station supervision. No other arm controller may run.
  KARMA can energize before inference and park on exit or error. The server
  cannot stop queued moves. A failed check blocks further responses. Restart
  with a new reference each episode.

KARMA records the rollout at a requested 30 Hz. The server logs request JPEGs
and proposed targets at the lower request rate in runs/yambox-*/inference.
The server plans once per phase and checks tracking at chunk boundaries.
Depth support cannot establish bottle identity. Pose tolerances and image
thresholds are experimental. No physical performance has been measured.
