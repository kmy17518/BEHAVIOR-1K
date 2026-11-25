#!/usr/bin/env python3
"""Fit an operator's glove teleoperation settings (``--retargeter adaptive``) to saved guided calibration movements.

``launch_hand_bench.py --calibrate-retarget <file>`` does the same during a guided session; this script refits from the
``.pairs.npz`` files a calibration saved (``--calibrate-retarget`` or ``--calibrate-joints``; they keep the glove
skeleton since 2026-11-24):

    python dex_teleop/scripts/fit_retarget_config.py ~/emg_teleop_data/retarget_<operator>.pairs.npz \
        --output ~/emg_teleop_data/retarget_<operator>_v2.yaml

The guided steps say what each frame should look like: in 'pinches' the thumb touches each fingertip in turn, and the
other guided steps have no tip pinch. Several sessions of one operator with one glove calibration are pooled. What is
fitted, and why: ``retargeting/landmark_calibration.py``. The report then runs glove teleoperation over every step with
the settings before and after the fit. ``--report-only`` skips the fit and compares two settings files on the data.

Use the file with ``launch_hand_bench.py`` / ``launch_og.py --retarget-config <file>``, and re-teach the joint table
with it:

    python dex_teleop/scripts/fit_joint_table.py <pairs.npz> --reteach --retarget-config <file> --output <table>.yaml
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as _dt
import hashlib
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dex_teleop.retargeting.joint_calibration import load_pairs  # noqa: E402
from dex_teleop.retargeting.landmark_calibration import (  # noqa: E402
    evaluate,
    operator_settings,
    report_lines,
    threshold_lines,
    with_settings,
    write_operator_file,
)
from dex_teleop.retargeting.retargeter import LandmarkRetargeter  # noqa: E402

PACKAGED_CONFIG = Path(__file__).resolve().parents[1] / "src/dex_teleop/retargeting/configs/sharpa.yaml"


def _fingerprint(path: Path) -> dict[str, str]:
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _report(labelled_configs: dict[str, dict], steps, jobs: int) -> dict[str, dict]:
    print(f"\nRe-running glove teleoperation over {sum(len(s.timestamps) for s in steps)} frames, " + " and ".join(labelled_configs) + "...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {label: pool.submit(evaluate, config, steps) for label, config in labelled_configs.items()}
        report = {label: future.result() for label, future in futures.items()}
    for line in report_lines(report):
        print(line)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="calibration .pairs.npz (--calibrate-retarget or --calibrate-joints)"
    )
    parser.add_argument("--output", type=Path, help="settings file to write (must not exist)")
    parser.add_argument(
        "--retarget-config",
        type=Path,
        help="a settings file to start from (default: configs/sharpa.yaml alone); with --report-only, the one to score",
    )
    parser.add_argument("--no-report", action="store_true", help="skip re-running glove teleoperation before and after")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="no fit: compare --against with --retarget-config on the inputs",
    )
    parser.add_argument(
        "--against", type=Path, help="with --report-only: the settings to compare with (default: configs/sharpa.yaml)"
    )
    parser.add_argument("--jobs", type=int, default=2, help="processes for the report (default 2: before and after)")
    args = parser.parse_args(argv)
    if args.report_only == (args.output is not None):
        raise SystemExit("give --output (fit and write a settings file) or --report-only (compare two), not both")
    if args.against is not None and not args.report_only:
        raise SystemExit("--against goes with --report-only")
    if args.output is not None and args.output.exists():
        raise SystemExit(f"{args.output} already exists; give the file a new name")

    base_config = LandmarkRetargeter.from_hand_model("sharpa", "right", operator_config=args.retarget_config).config
    steps = []
    for path in args.inputs:
        if path.suffix != ".npz":
            raise SystemExit(f"{path}: give calibration .pairs.npz files (their guided steps label the frames)")
        loaded = load_pairs(path, tuple(str(name) for name in np.load(path)["joint_names"]))
        if any(step.landmarks_m is None for step in loaded):
            raise SystemExit(f"{path}: no glove skeleton saved (calibrations before 2026-11-24); calibrate again")
        print(f"{path.name}: " + ", ".join(f"'{step.key}' {len(step.timestamps)}" for step in loaded) + " frames")
        steps.extend(loaded)

    if args.report_only:
        if args.against is None and args.retarget_config is None:  # configs/sharpa.yaml as it is now, alone
            _report({"packaged": base_config}, steps, args.jobs)
            return
        against = LandmarkRetargeter.from_hand_model("sharpa", "right", operator_config=args.against).config
        labels = (
            "packaged" if args.against is None else args.against.stem,
            "packaged" if args.retarget_config is None else args.retarget_config.stem,
        )
        if labels[0] == labels[1]:
            labels = ("before", "after")
        _report({labels[0]: against, labels[1]: base_config}, steps, args.jobs)
        return

    settings, measured, notes = operator_settings(steps)
    before = base_config["retarget"]["pinch_thresholds"]
    print()
    for line in threshold_lines(measured, before, settings["pinch_thresholds"]):
        print(line)
    for note in notes:
        print(f"  note: {note}")
    report = None
    if not args.no_report:
        report = _report({"before": base_config, "after": with_settings(base_config, settings)}, steps, args.jobs)

    # the file holds what differs from configs/sharpa.yaml: the start file's settings with the fitted ones over them
    # (the fitted pinch_thresholds give every finger both thresholds)
    start = {}
    if args.retarget_config is not None:
        start = dict((yaml.safe_load(args.retarget_config.expanduser().read_text()) or {}).get("retarget") or {})
    record = {
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "inputs": [str(path) for path in args.inputs],
        "steps": {path.name: [str(key) for key in np.load(path)["step_keys"]] for path in args.inputs},
        "base_config": _fingerprint(PACKAGED_CONFIG),
        "start_operator_config": None if args.retarget_config is None else _fingerprint(args.retarget_config.expanduser()),
        "measured_mm": measured,
        "pinch_thresholds_before": before,
        "notes": notes,
        "report": report,
    }
    write_operator_file(args.output, {**start, **settings}, record, written_by="scripts/fit_retarget_config.py")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
