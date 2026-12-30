"""Explicit commands for file-based experiments and passive lab capture."""

import argparse
import json
from pathlib import Path

from openpi_control import cameras
from openpi_control.protocol import topics_for
from r2s2r.real2sim.calibration import charuco, sheets

from yam_r2s.reconstruction.calibration import NOMINAL, calibrate, corners
from yam_r2s.reconstruction.pipeline import build
from yam_r2s.reconstruction.recording import ROLES, SIDES, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="List camera ASIC -> SDK serials")
    board = commands.add_parser("board")
    board.add_argument("pdf", type=Path)
    measured = commands.add_parser("measure")
    measured.add_argument("json", type=Path)
    measured.add_argument("mm", nargs=2, type=float, metavar="MM", help="long and short scales")
    cap = commands.add_parser("capture", help="Camera burst with passive local state subscriptions")
    cap.add_argument("out", type=Path)
    cap.add_argument("--kind", required=True, choices=["fit", "holdout", "scene"])
    state = cap.add_mutually_exclusive_group(required=True)
    state.add_argument("--session", help="Existing KARMA session ID")
    state.add_argument("--camera-only", action="store_true", help="No state subscriptions")
    pair = commands.add_parser("bind", help="Pair camera-only stop with recorded state")
    pair.add_argument("folder", type=Path)
    pair.add_argument("log", type=Path)
    pair.add_argument("out", type=Path)
    cap.add_argument("--camera-serial", action="append", required=True, metavar="ROLE=ASIC")
    cap.add_argument("--frames", type=int, default=6)
    cap.add_argument("--board", type=Path, help="Report usable ChArUco corners after saving")
    solve = commands.add_parser("calibrate")
    solve.add_argument("stops", type=Path)
    solve.add_argument("board", type=Path)
    solve.add_argument("out", type=Path)
    run = commands.add_parser("build")
    run.add_argument("calibration", type=Path)
    run.add_argument("scene", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--use", nargs="+", choices=ROLES, default=["top", "left_wrist"])
    synth = commands.add_parser("synthetic")
    synth.add_argument("out", type=Path)
    args = p.parse_args()
    match args.command:
        case "devices":
            print(json.dumps(cameras.sdk_present_asic_serials(), indent=2))
        case "board":
            print(sheets.write(NOMINAL, pdf_path=args.pdf))
        case "measure":
            write_json(args.json, sheets.printed(NOMINAL, {"A": args.mm}))
        case "capture":
            from yam_r2s.reconstruction.capture import capture

            if args.out.exists():
                p.error("Use a new stop directory")
            topics = (
                None if args.camera_only else {s: topics_for(args.session, s).state for s in SIDES}
            )
            serials = cameras.parse_camera_overrides(args.camera_serial)
            stop = capture(args.kind, serials, topics, args.frames)
            stop.save(args.out)
            print(args.out, stop.q)
            if args.board:
                boards = charuco.BoardSet.load(args.board)
                detectors = boards.detectors()
                for role, batch in stop.frames.items():
                    found = corners(boards, detectors, batch)
                    print(role, "usable corners", {k: len(v["ids"]) for k, v in found.items()})
        case "bind":
            from yam_r2s.reconstruction.capture import bind

            bind(args.folder, args.log, args.out)
        case "calibrate":
            print(json.dumps(calibrate(args.stops, args.board, args.out)["errors"], indent=2))
        case "build":
            print(json.dumps(build(args.calibration, args.scene, args.out, args.use), indent=2))
        case "synthetic":
            from yam_r2s.reconstruction.fixtures import fixture

            folder = args.out
            fixture(folder)
            cal = calibrate(folder / "stops", folder / "board.json", folder / "fit")
            print(json.dumps(cal["errors"], indent=2))
            metrics = build(
                folder / "fit/calibration.json",
                folder / "scene",
                folder / "result",
                ("top", "left_wrist"),
            )
            print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
