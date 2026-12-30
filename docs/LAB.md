# Static workcell calibration and scene capture

Run in Bash from this repository's root after the [isolated setup](../README.md). This optional ChArUco workflow is separate from the [marker-free bottle setup](PACK05.md#marker-free-station-fit). These commands never start an arm session or send an action. They require the three cameras to be available exclusively. Do not invoke a hardware startup procedure for this module. A full hand-eye fit requires independent measured joint states at varied stationary poses. If those are unavailable, collect the print and camera checks only. One fixed arm configuration cannot identify both transforms.

## 1. Print and measure

```bash
source activate.sh
LAB="calibration/yam-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LAB"
python -m yam_r2s board "$LAB/A.pdf"
printf 'Session directory %s\n' "$LAB"
```

Print the PDF on A4 at actual size. Check the scale bars from first to last tick on the long and short sides of the pattern. Nominal lengths are 238 and 170 mm. Enter the **measured** lengths, in that order.

```bash
read -r -p 'Measured long and short scales in mm, separated by a space > ' LONG SHORT
python -m yam_r2s measure "$LAB/board.json" "$LONG" "$SHORT"
```

Keep the sheet flat, fixed and flush to the table for all fit and holdout stops. The top camera should see the entire pattern. Each wrist needs views of it. In portrait print orientation the world origin is the pattern's lower-left corner, +X up the long edge, +Y to the left, +Z out of the paper. The solver assumes zero board thickness. Save the measurements and the print orientation.

## 2. Identify cameras and test the print

The device listing maps ASIC serials on the left to SDK serials on the right. Identify physical roles by the actual hardware labels or controlled camera enumeration. KARMA's packaged serials are illustrative. Use the **ASIC** keys. Keep role assignments fixed. Use the same shell for the following steps.

```bash
python -m yam_r2s devices
read -r -p 'Top, left wrist, right wrist ASIC serials, separated by spaces > ' TOP LEFT RIGHT
CAMERAS=(--camera-serial "top=$TOP" --camera-serial "left_wrist=$LEFT" \
         --camera-serial "right_wrist=$RIGHT")
python -m yam_r2s capture "$LAB/print-check" --camera-only --kind fit \
  --board "$LAB/board.json" --frames 6 "${CAMERAS[@]}"
```

This opens the cameras only. Check the printed corner counts. An empty dictionary means no board passed the visibility checks. Verify sharpness, framing, glare, scale and role identity. To inspect the first images locally, export them to PNG.

```bash
python - "$LAB/print-check" <<'PY'
from pathlib import Path
import sys
import cv2
from yam_r2s.reconstruction.recording import Stop
folder = Path(sys.argv[1])
stop = Stop.load(folder, require_state=False)
for role, frames in stop.frames.items():
    assert cv2.imwrite(str(folder / f"{role}.png"), frames[0].rgb[:, :, ::-1])
PY
```

Each stop starts all three serial-bound streams (848×480, 30 Hz, RGB8 and Z16), drops 30 frames per stream and takes parallel bursts. The SDK aligns depth to color. The reader applies the device scale and undistorts both grids for nonzero Brown-Conrady coefficients. Other nonzero models fail explicitly. Zero depth means missing. Inspect the actual serial, model, distortion, factory depth intrinsics, depth-to-color transform, scale, frame numbers, clocks and host receipt times in `stop.json`. The top camera may differ from the CAD D405, for example a D435. Verify supported modes, housing and extrinsics on site.

## 3. Record stationary calibration stops

Use either path below. The board and overhead mount must remain fixed. Plan around 10–15 usable fit views **per wrist** covering varied distances and rotations about multiple axes, plus at least three distinct holdout views per wrist. The solver requires at least four usable fit views and one holdout per wrist. A view needs six non-collinear detected corners and incidence at most 65 degrees. Plan the split in advance. Do not select fit views using holdout errors.

### A. An independently operated KARMA session already publishes both followers

Use only if the local state publishers already exist and no other process owns the cameras. Confirm that the logical names are `left` and `right` and that the session ID matches both `--topic_state` arguments. These are read-only process inspection and camera commands.

```bash
ps -eo args= | grep -oE -- '--topic_state openpi\.[^ ]+\.(left|right)\.state'
read -r -p 'Existing session ID between openpi. and .left.state > ' SESSION
yam_capture_stop() {
  python -m yam_r2s capture "$LAB/stops/$2" --kind "$1" --session "${SESSION:?}" \
    --board "$LAB/board.json" --frames 6 "${CAMERAS[@]}"
}
yam_capture_stop fit fit-01
```

Call the function once at each independently available stationary pose, with a fresh label. For example, at the next fit stop use `yam_capture_stop fit fit-02`. At the first reserved holdout use `yam_capture_stop holdout holdout-01`. Do not loop at a single pose. Inspect the per-role counts after every stop. A wrist may be out of view at some stops. Collect enough usable views of each. If no matching session is present, this path cannot acquire joint state.

### B. Camera-only acquisition with separately recorded joint data

Use this path when a simultaneous independent log provides the same two followers' measured states. The raw burst stays separate. The second command writes a new bound stop. Run it only when the corresponding log exists.

```bash
python -m yam_r2s capture "$LAB/raw/fit-01" --camera-only --kind fit \
  --board "$LAB/board.json" --frames 6 "${CAMERAS[@]}"
python -m yam_r2s bind "$LAB/raw/fit-01" "$LAB/states.json" "$LAB/stops/fit-01"
```

Repeat with new labels and `--kind holdout` for held-out stops. `states.json` is a JSON object with keys `left` and `right`, each a time-ordered list of samples. The required sample fields are integer `host_ns` from the same host's `time.monotonic_ns()` clock and boot, increasing integer `sequence`, seven measured values `q` (six radians and native opening fraction) and seven measured `age_ms` values. The `telemetry.samples` field of a path A recording has this structure. Preserve clock provenance. Never substitute commands, assumed poses or zero ages. Unbound stops are rejected by calibration and reconstruction.

For both paths the state checks require at least three samples per side bracketing the burst, no gap over 100 ms and ages from 0 to 50 ms. Joint position peak-to-peak limits are 0.003 rad and 0.02 opening fraction. Corresponding camera receipts must be within 80 ms. These are research filters for static stops. Host receipt includes transport delay and is not exposure synchronization. SDK clocks may have different time domains. Reacquire rejected stops. Keep incomplete or invalid folders outside `stops/`.

## 4. Solve offline and inspect

```bash
python -m yam_r2s calibrate "$LAB/stops" "$LAB/board.json" "$LAB/fit"
```

Review usable views, detected corner jitter, fit convergence, per-camera fit and holdout reprojection RMS and p95. Compare recovered base separation, orientation, table-relative heights and wrist offsets against independent measurements. A repeated top frame alone cannot establish metric accuracy. Investigate poor coverage, large residuals, implausible transforms or wrong joint conventions before interpreting a scene. No automatic lab acceptance threshold has been established. Use a new fit directory for repeated solves.

## 5. Capture the scene and compare

After calibration remove the print without disturbing the rig. Use separated opaque upright boxes with exposed flat tops. Record independent box dimensions, locations, orientation and table edges for a geometry check. Keep the scene and arms stationary throughout the burst.

```bash
python -m yam_r2s capture "$LAB/scene" --kind scene --session "${SESSION:?}" \
  --frames 6 "${CAMERAS[@]}"
```

For path B use these two commands instead.

```bash
python -m yam_r2s capture "$LAB/raw/scene" --kind scene --camera-only --frames 6 "${CAMERAS[@]}"
python -m yam_r2s bind "$LAB/raw/scene" "$LAB/states.json" "$LAB/scene"
```

Reconstruct from top and left wrist, reserving right wrist for a separate viewpoint check. Subsequent commands require no devices.

```bash
python -m yam_r2s build "$LAB/fit/calibration.json" "$LAB/scene" "$LAB/result" \
  --use top left_wrist
cat "$LAB/result/validation.json"
```

Compare the three PNG strips, coverage, object-region errors and estimated dimensions in `scene.json` with the independent measurements. Check whether any objects merged, disappeared or initially penetrate the robot. This validation describes one static scene. It cannot establish dynamic transfer or hardware readiness. Keep the run under ignored `calibration/` with its original bursts, logs and notes.
