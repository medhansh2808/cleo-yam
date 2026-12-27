# Synthetic baseline

The two-box fixture uses 10 fit stops and three holdout stops at 848 × 480. The scene builder fits geometry using the top and left wrist cameras, with the right wrist reserved for comparison.

- [Calibration residuals](calibration-errors.json)
- [Top and left wrist validation](validation.json)
- [Top-only ablation](validation-top-only.json)
- [Right wrist comparison image](right_wrist.png)
- [Printable ChArUco board](charuco-board-a.pdf)

On the held-out right wrist, adding the left wrist view improved object IoU from 0.627 to 0.929 and reduced object-region depth MAE from 24.99 mm to 3.51 mm. Both reports refer to the same artificial scene. The separate dynamics test uses two free blocks and confirms that the coupled grippers close, lift and release them.

From the repository root after setup, generate a fresh copy and rerun the ablation.

```bash
source activate.sh
RUN="outputs/baseline-$(date +%s)"
python -m yam_r2s synthetic "$RUN"
python -m yam_r2s build "$RUN/fit/calibration.json" "$RUN/scene" "$RUN/top-only" --use top
python -m pytest tests/test_station.py -q
```

The PNG panels show the synthetic reference, reconstruction, overlay and signed depth error. The fixture is recreated by code. Large RGB-D bursts, generated MJCF and point clouds stay in the output directory.
