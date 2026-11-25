"""One-process ARAT launcher for multi-source dexterous hand teleoperation."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
from functools import partial
import gc
import hashlib
import logging
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from dex_teleop.arat import AratTask, AratTaskCatalog
from dex_teleop.arat.camera_rig import (
    apply_camera_lens_models,
    build_camera_sensor_configs,
    camera_rig_names,
    layout_camera_ids,
    load_camera_rig,
)
from dex_teleop.arat.eval import AratSessionScorer, load_rubrics
from dex_teleop.arat.eval.report import (
    format_item_summary,
    format_session_summary,
    make_results_dir,
    write_item_result,
    write_session_result,
)
from dex_teleop.arat.arms import (
    AratArm,
    arm_provenance,
    load_arat_arms,
    task_reach,
    write_arm_provenance,
)
from dex_teleop.arat.reset_poses import (
    DEFAULT_RESET_POSE,
    add_reset_pose_argument,
    reset_joint_positions,
)
from dex_teleop.arat.scene import (
    ROBOT_DATASET_NAME,
    ROBOT_END_EFFECTOR,
    ROBOT_NAME,
    ROBOT_MODEL,
    get_task_scene_data,
    get_task_scene_path,
    validate_runtime_assets,
)
from dex_teleop.emg import (
    ActionTimingSample,
    EmgSession,
    emg_staging_path,
    merge_emg_recording,
    write_action_timing_episodes,
)
from dex_teleop.omnigibson.assisted_grasp_trace import write_assisted_grasp_episodes
from dex_teleop.omnigibson.evaluation_trace import (
    build_step_evaluation,
    write_evaluation_episodes,
)
from dex_teleop.omnigibson.hand_pose_recording import (
    HumanHandPoseSample,
    write_hand_pose_episodes,
)
from dex_teleop.omnigibson.hand_tracking_recording import HandTrackingRecordingSession
from dex_teleop.omnigibson.launch_config import (
    add_launch_config_arguments,
    parse_launch_arguments,
)
from dex_teleop.omnigibson.teleop_telemetry import WristTelemetry, target_position_world
from dex_teleop.retargeting import SUPPORTED_RETARGETERS, create_hand_retargeter
from dex_teleop.runtime import (
    MultiSourceTrackingWorker,
    ProcessTrackingWorker,
    TrackingRetargetingWorker,
)
from dex_teleop.tracking import (
    ArticulationFrameTransform,
    HandObservationFuser,
    HTSSource,
    SourceUnavailableError,
)
from dex_teleop.tracking.dexemg import DexemgArticulationSource
from dex_teleop.tracking.vive_wrist import ViveUltimateWristSource, default_tracker_to_wrist
from dex_teleop.tracking.manus import (
    MANUS_BACKENDS,
    MANUS_TRACKER_FEEDS,
    MANUS_WRIST_COMPOSITIONS,
    ManusIntegratedSource,
    default_manus_bridge_path,
    discover_manus_python_sdk,
    discover_manus_sdk,
)
from dex_teleop.tracking.manus_calibration import ManusCoreCalibration
from dex_teleop.tracking.transforms import RigidTransform
from dex_teleop.tracking.vive_ultimate import VUT_DEFAULT_FRAME, VUT_DEFAULT_SOCKET, VUT_FRAMES
from dex_teleop.types import Handedness


LOGGER = logging.getLogger(__name__)
# How long the control loop waits for the tracking streams' bookkeeping to catch up after one of its own
# iterations blocked for longer than --maximum-frame-age (see wait_for_fresh_streams).
STREAM_CATCH_UP_SECONDS = 0.5
# Presets describe teleoperation runs; these modes construct no tracking source
# or recording, so the preset is not applied when either flag is present.
PRESET_SKIP_FLAGS = ("--view-only", "--list-tasks")
# Physical tracking providers; the registry key equals the CLI/YAML name.
TRACKING_SOURCES = ("quest", "manus")
# dexemg (fingers decoded from the wrist EMG band) is articulation-only; vive (the VIVE Tracker Ultimate
# read directly from VIVE Hub, no glove) is wrist-only.
ARTICULATION_SOURCES = (*TRACKING_SOURCES, "dexemg")
WRIST_SOURCES = (*TRACKING_SOURCES, "vive_ultimate")
DEFAULT_TRACKING_SOURCE = "quest"
ROBOT_COMPOSED_MODEL = f"{ROBOT_MODEL}_{ROBOT_END_EFFECTOR}"
ROBOT_PRIM_PATH = f"/controllable__{ROBOT_COMPOSED_MODEL}__{ROBOT_NAME}"
# The arms that can run the ARAT tasks (--arm); the default is the Franka the task instances were
# laid out for, whose robot, pose and reset poses are exactly the constants above.
ARAT_ARMS = load_arat_arms()
CAMERA_TOGGLE_DEBOUNCE_SECONDS = 0.25
RESET_KEY_DEBOUNCE_SECONDS = 1.0
DEFAULT_RECORDING_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "recordings"


def _optional_positive_float(value: str) -> float | None:
    if value.lower() in {"none", "off", "disabled"}:
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite, or 'none'")
    return parsed


def _float_tuple(count: int):
    """Argparse type for ``"x,y,z"``-style vectors (YAML presets pass one scalar)."""

    def parse(value: str) -> tuple[float, ...]:
        parts = [part for part in str(value).replace(";", ",").replace(" ", ",").split(",") if part]
        try:
            numbers = tuple(float(part) for part in parts)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"expected {count} comma-separated numbers") from error
        if len(numbers) != count or not all(math.isfinite(number) for number in numbers):
            raise argparse.ArgumentTypeError(f"expected {count} finite comma-separated numbers")
        return numbers

    parse.__name__ = f"float{count}"
    return parse


@dataclass(frozen=True)
class TrackingSelection:
    """Explicit control and record-only tracking-provider selection."""

    hand_source: str
    wrist_source: str
    record_hand_sources: tuple[str, ...]
    record_wrist_sources: tuple[str, ...]

    @property
    def articulation_sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.hand_source, *self.record_hand_sources)))

    @property
    def wrist_sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.wrist_source, *self.record_wrist_sources)))


class GracefulShutdown:
    """Turn SIGINT into a stop request so recording can finish before Kit shuts down."""

    def __init__(self) -> None:
        self.requested = False

    def install(self) -> None:
        # OmniGibson installs its own handler every time the simulator launches.
        # Install ours only after Environment construction so it wins.
        signal.signal(signal.SIGINT, self)

    def __call__(self, _signum, _frame) -> None:
        if not self.requested:
            print(
                "\nCtrl+C received; finishing the current simulator operation and saving the recording...",
                flush=True,
            )
        self.requested = True


def _shutdown_omnigibson(og_module) -> None:
    """Close OmniGibson without treating its successful pre-launch exit as an error."""

    try:
        og_module.shutdown()
    except SystemExit as error:
        if error.code not in (None, 0):
            raise


def _freeze_loaded_heap() -> None:
    """Keep everything allocated while loading the scene out of full collections.

    A full garbage collection walks every tracked object while holding the GIL.
    Isaac Sim and a loaded scene leave about 1.4 million of them, so an automatic
    full collection mid-loop stalls the simulation and the tracking readers for
    about half a second. Call ``gc.unfreeze()`` before loading another scene so
    the previous one's reference cycles can still be reclaimed.
    """

    gc.collect()
    gc.freeze()


def add_tracking_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Declare the hand/wrist source, retargeting, HTS, MANUS, and VIVE options.

    Shared by the ARAT launcher and the wrist bench so both accept the same
    tracking flags and launch presets (``configs/*.yaml``); the helpers
    ``_resolve_tracking_selection``, ``_validate_manus_selection``,
    ``_create_tracking_sources`` and ``_create_worker`` read exactly these.
    """

    parser.add_argument(
        "--hand-source",
        choices=ARTICULATION_SOURCES,
        help=(
            "Articulation provider used for control (quest is the Quest Hand Tracking Streamer; dexemg "
            "is the wrist EMG band decoded by the dexemg bridge, dex_teleop/scripts/dexemg_bridge.py)"
        ),
    )
    parser.add_argument(
        "--wrist-source",
        choices=WRIST_SOURCES,
        help=(
            "Anatomical-wrist provider (manus: the VIVE Ultimate Tracker through the MANUS "
            "sidecar, from VIVE Hub for Linux in Integrated mode or from Windows Core in Remote mode; "
            "vive_ultimate: the same tracker read directly from VIVE Hub for Linux, no glove)"
        ),
    )
    parser.add_argument(
        "--record-hand-source",
        choices=ARTICULATION_SOURCES,
        action="append",
        default=[],
        help="Also acquire this articulation source at native rate; may be repeated",
    )
    parser.add_argument(
        "--record-wrist-source",
        choices=WRIST_SOURCES,
        action="append",
        default=[],
        help="Also acquire this wrist source at native rate; may be repeated",
    )
    parser.add_argument(
        "--retargeter", choices=SUPPORTED_RETARGETERS, default="adaptive"
    )
    parser.add_argument(
        "--contact-pull",
        action="store_true",
        help=(
            "--retargeter joint: also draw the thumb and a finger slowly together when their pads come within 10 mm; "
            "off: the pads only stop at contact"
        ),
    )
    parser.add_argument(
        "--joint-table",
        help=(
            "An operator's calibrated table for --retargeter joint (launch_hand_bench.py --calibrate-joints); "
            "default: the packaged one"
        ),
    )
    parser.add_argument(
        "--retarget-config",
        help=(
            "An operator's settings for --retargeter adaptive, laid over retargeting/configs/<hand model>.yaml "
            "(scripts/fit_retarget_config.py)"
        ),
    )
    parser.add_argument(
        "--tracking-process",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Parse, fuse, and retarget hand tracking in a child process so it "
            "cannot slow the simulator"
        ),
    )
    parser.add_argument(
        "--retarget-once-per-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Retarget only the newest frame, at most once per simulator step, "
            "instead of every frame"
        ),
    )
    parser.add_argument(
        "--hand-model", choices=("shadow", "sharpa", "wuji"), default="sharpa"
    )
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--protocol", choices=("udp", "tcp"), default="udp")
    parser.add_argument(
        "--maximum-source-skew",
        type=float,
        default=0.05,
        help="Maximum articulation-to-wrist capture-time skew in seconds (default: 0.05)",
    )
    parser.add_argument(
        "--articulation-wrist-calibration",
        help=(
            "Optional JSON rigid transform from the articulation source's local basis "
            "to the selected anatomical-wrist basis"
        ),
    )
    parser.add_argument(
        "--manus-sdk-root",
        default=str(Path.home() / "Desktop/emg/manus"),
        help=(
            "MANUS SDK root (the extracted MANUS_Core_3.2.x_SDK_Linux folder or a parent with "
            "vendor/ManusSDK_v*/); the sidecar also searches ~/manus_setup"
        ),
    )
    parser.add_argument(
        "--manus-backend",
        choices=MANUS_BACKENDS,
        default="python",
        help=(
            "python: the pure-Python sidecar on the MANUS Core 3.2 Python SDK (default); "
            "native: the legacy C++ sidecar built with build_manus_bridge.sh"
        ),
    )
    parser.add_argument(
        "--manus-mode",
        choices=("integrated", "remote"),
        default="integrated",
        help=(
            "integrated: the SDK embeds MANUS Core on this Linux host (default); "
            "remote: connect to MANUS Core on a Windows machine"
        ),
    )
    parser.add_argument(
        "--manus-tracker-feed",
        choices=MANUS_TRACKER_FEEDS,
        default="none",
        help=(
            "Integrated only: vive_ultimate reads the VIVE Ultimate Tracker from VIVE Hub for "
            "Linux and injects it into MANUS as the wrist tracker"
        ),
    )
    parser.add_argument(
        "--vive-ultimate-socket",
        default=VUT_DEFAULT_SOCKET,
        help="VIVE Hub for Linux tracker_server socket (default: %(default)s)",
    )
    parser.add_argument(
        "--vive-ultimate-frame",
        choices=VUT_FRAMES,
        default=VUT_DEFAULT_FRAME,
        help=(
            "Axis convention of the tracker daemon: VIVE Hub reports OpenXR axes "
            "(x_right_y_up_z_back, default); HTC's standalone SDK server reports x_forward_z_up"
        ),
    )
    parser.add_argument(
        "--vive-tracker-id",
        help="Serial of the VIVE Ultimate on the wrist, as VIVE Hub lists it (--wrist-source vive_ultimate)",
    )
    parser.add_argument(
        "--vive-tracker-to-wrist-translation",
        type=_float_tuple(3),
        default=None,
        help="Tracker origin -> wrist joint offset in the tracker frame, m (default: the MANUS mount example)",
    )
    parser.add_argument(
        "--vive-tracker-to-wrist-rotation-xyzw",
        type=_float_tuple(4),
        default=None,
        help="Tracker -> wrist rotation, xyzw (default: identity)",
    )
    parser.add_argument(
        "--vive-tracker-stale-timeout",
        type=float,
        default=1.0,
        help="Fail wrist control when the tracker has no trackable pose for this long (s)",
    )
    parser.add_argument("--dexemg-host", default="127.0.0.1", help="dexemg bridge address (--hand-source dexemg)")
    parser.add_argument("--dexemg-port", type=int, default=8765, help="dexemg bridge TCP port")
    parser.add_argument(
        "--dexemg-startup-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the bridge's first hand (it must have recorded its neutral)",
    )
    parser.add_argument(
        "--dexemg-stale-timeout",
        type=float,
        default=1.0,
        help="Fail finger control when the bridge sends no hand for this long (s)",
    )
    parser.add_argument(
        "--manus-wrist-composition",
        choices=MANUS_WRIST_COMPOSITIONS,
        default="bridge",
        help=(
            "With a tracker feed: bridge composes the raw-skeleton wrist from the injected "
            "tracker pose itself (default); core relies on embedded Core's tracker handling"
        ),
    )
    parser.add_argument(
        "--manus-tracker-to-wrist-translation",
        type=_float_tuple(3),
        help=(
            "Tracker origin to wrist joint offset 'x,y,z' in meters, tracker frame (bridge "
            "composition; default: the MANUS Universal Mount example tracker-to-casing offset). "
            "Write --option=-0.003,-0.058,-0.043 when the first value is negative"
        ),
    )
    parser.add_argument(
        "--manus-tracker-to-wrist-rotation-xyzw",
        type=_float_tuple(4),
        help="Tracker to wrist rotation 'x,y,z,w' (default: identity)",
    )
    parser.add_argument(
        "--manus-tracker-to-casing-translation",
        type=_float_tuple(3),
        help="Tracker to MANUS Universal Mount offset 'x,y,z' sent to Core as the tracker offset",
    )
    parser.add_argument(
        "--manus-tracker-to-casing-rotation-xyzw",
        type=_float_tuple(4),
        help="Tracker to mount rotation 'x,y,z,w' sent to Core (default: identity)",
    )
    parser.add_argument(
        "--manus-haptics",
        action="store_true",
        help=(
            "Vibrate the Metaglove Pro Haptic fingers from simulated contact forces "
            "(Isaac Teleop-style per-finger haptics; python backend)"
        ),
    )
    parser.add_argument("--manus-haptics-min-force", type=float, default=0.5, help="Contact force (N) that starts vibration")
    parser.add_argument("--manus-haptics-max-force", type=float, default=6.0, help="Contact force (N) at full amplitude")
    parser.add_argument("--manus-haptics-min-amplitude", type=float, default=0.15, help="Amplitude floor while touching")
    parser.add_argument("--manus-haptics-smoothing", type=float, default=0.5, help="Decay smoothing factor per update (1 = none)")
    parser.add_argument("--manus-haptics-rate", type=float, default=30.0, help="Maximum haptic command rate in Hz")
    parser.add_argument(
        "--manus-haptics-grasp-hold",
        type=float,
        default=0.35,
        help="Amplitude on the grasping digits while the assisted grasp holds an object (0 = no grasp cue; default 0.35)",
    )
    parser.add_argument(
        "--manus-haptics-grasp-pulse",
        type=float,
        default=0.15,
        metavar="S",
        help="Length of the full-amplitude pulse on the grasping digits when the assisted grasp welds (default 0.15 s)",
    )
    parser.add_argument(
        "--manus-core-host",
        help="Remote Core selector: exact discovered IP, exact name, or sorted zero-based index",
    )
    parser.add_argument(
        "--manus-loopback-only",
        action="store_true",
        help="Restrict MANUS Remote discovery to Core on this Linux host",
    )
    parser.add_argument(
        "--manus-tracker-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable tracker ID/role/quality diagnostics (default: Remote mode or a tracker feed)",
    )
    parser.add_argument(
        "--manus-tracker-stale-timeout",
        type=float,
        default=0.25,
        help="Maximum age of the expected Ultimate update before wrist control fails",
    )
    parser.add_argument(
        "--manus-expected-tracker-id",
        help="Mandatory exact Ultimate ID for a MANUS wrist role",
    )
    parser.add_argument(
        "--manus-expected-tracker-user-id",
        type=int,
        help=(
            "MANUS Core user that owns the tracker; mandatory in Remote mode, optional with "
            "the VIVE Ultimate feed (default: the user owning the selected glove)"
        ),
    )
    parser.add_argument(
        "--manus-bridge", help="Pre-built matching MANUS C++ bridge executable (native backend)"
    )
    parser.add_argument(
        "--manus-calibration", help="MANUS .mcal file for the selected hand"
    )
    parser.add_argument(
        "--manus-core-calibration",
        help=(
            "Measured Core-world to robot-frame and anatomical-wrist calibration JSON; "
            "omit to use the built-in axis-convention default (Core Y-up to Z-up)"
        ),
    )
    parser.add_argument(
        "--manus-settings-dir", help="Writable MANUS SDK settings directory"
    )
    parser.add_argument("--manus-log-dir", help="Writable MANUS SDK log directory")
    parser.add_argument("--manus-startup-timeout", type=float, default=35.0)
    parser.add_argument("--manus-connect-timeout", type=int, default=15)
    parser.add_argument("--manus-glove-timeout", type=int, default=15)
    parser.add_argument("--manus-reconnect-timeout", type=int, default=15)
    parser.add_argument("--manus-discovery-wait", type=int, default=1)
    return parser


def _parser(catalog: AratTaskCatalog) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_launch_config_arguments(parser)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", choices=tuple(catalog.tasks))
    selection.add_argument("--subscale", choices=tuple(catalog.subscales))
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument(
        "--camera-rig",
        choices=camera_rig_names(),
        help="Override the task catalog's camera rig for this launch",
    )
    add_tracking_arguments(parser)
    parser.add_argument(
        "--recording-path",
        help=(
            "Record to this HDF5 file (single-task only); defaults to "
            "dex_teleop/outputs/recordings/<task>.hdf5"
        ),
    )
    parser.add_argument(
        "--record-hand-poses",
        action="store_true",
        help=(
            "Store the action-aligned 21-landmark compatibility pose plus all enabled "
            "native-rate articulation/wrist streams and provenance in the recording HDF5"
        ),
    )
    parser.add_argument(
        "--emg",
        action="store_true",
        help="Record synchronized native-rate OYMotion EMG and show it in a docked Kit window",
    )
    parser.add_argument(
        "--emg-bridge",
        action="store_true",
        help=(
            "Record the EMG through the running dexemg bridge instead of connecting to the band (implies --emg). "
            "The bridge keeps the band, so this works while teleoperating with the glove (the bridge only "
            "supplies the samples) and with --hand-source dexemg (it decodes and supplies the samples). "
            "Bridge address: --dexemg-host / --dexemg-port"
        ),
    )
    parser.add_argument(
        "--emg-device",
        help="OYMotion device name substring or Bluetooth address (auto-selects when exactly one is found)",
    )
    parser.add_argument(
        "--emg-adapter",
        default="hci0",
        help="Linux Bluetooth adapter used by the Synchroni SDK (default: hci0)",
    )
    parser.add_argument(
        "--emg-sdk-path",
        help="Path containing the Synchroni SDK's sensor package if it is not installed in behavior_dex",
    )
    parser.add_argument(
        "--emg-hpf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable the firmware 0.5 Hz HPF (default: enabled)",
    )
    parser.add_argument(
        "--emg-lpf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable the firmware 80 Hz LPF (default: enabled)",
    )
    parser.add_argument(
        "--emg-notch",
        choices=("off", "50", "60", "both"),
        default=None,
        help="Explicit firmware mains-notch selection (default: both, i.e. every firmware filter on, as HandSync records)",
    )
    parser.add_argument("--emg-scan-ms", type=int, default=5000)
    parser.add_argument("--emg-connect-timeout", type=float, default=45.0)
    parser.add_argument(
        "--no-emg-display",
        action="store_true",
        help="Record EMG without creating the native OmniGibson waveform dock",
    )
    parser.add_argument(
        "--visualize-decoder",
        action="store_true",
        help="Decode EMG with VEMG2Pose and show the hand in a docked window",
    )
    parser.add_argument(
        "--display",
        choices=("decoder",),
        help="Display an optional panel; 'decoder' is an alias for --visualize-decoder",
    )
    parser.add_argument(
        "--emg2pose-root",
        help="emg2pose checkout (defaults to the emg2pose directory beside this repository)",
    )
    parser.add_argument(
        "--emg2pose-checkpoint",
        help="VEMG2Pose checkpoint; defaults inside --emg2pose-root",
    )
    parser.add_argument(
        "--emg2pose-device",
        help="Torch decoder device: auto, cpu, cuda, or cuda:N (default: auto)",
    )
    parser.add_argument(
        "--emg2pose-inference-hz",
        type=float,
        help="Target decoded-hand update rate (default: 5 Hz; 10-15 Hz is practical on CUDA)",
    )
    parser.add_argument(
        "--view-only",
        action="store_true",
        help="Load the selected saved scene without a robot or hand-tracking source",
    )
    add_reset_pose_argument(
        parser,
        sorted(
            {
                name
                for key in ARAT_ARMS.names
                for stance in (ARAT_ARMS.arm(key).stances or {}).values()
                for name in stance.reset_poses
            }
        ),
    )
    parser.add_argument(
        "--arm",
        choices=ARAT_ARMS.names,
        default=ARAT_ARMS.default_arm,
        help=(
            "Arm carrying the right Sharpa hand: franka (default, the arm the task instances were laid out "
            "for) or tianji (Marvin M6 CCS; stands at its own base pose and start configuration from "
            "arat/arms.yaml, see docs/tianji-arat.md)"
        ),
    )
    parser.add_argument(
        "--allow-unreachable",
        action="store_true",
        help="Load a task even when the selected arm cannot reach all of its targets from its base pose",
    )
    parser.add_argument(
        "--assisted-grasp",
        action="store_true",
        help=(
            "Weld an object to the hand while the teleoperated fingers hold it in opposition "
            "(OmniGibson assisted grasping, driven by the fingers actually touching the object "
            "instead of the robot definition's fixed finger pairs)"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-debug",
        action="store_true",
        help="Store action-aligned weld, joint-break, contact-force, penetration, and kinematic diagnostics",
    )
    parser.add_argument(
        "--assisted-grasp-break-force",
        type=_optional_positive_float,
        default=100.0,
        metavar="N|none",
        help="PhysX weld break force in newtons; use 'none' to disable (default: 100)",
    )
    parser.add_argument(
        "--assisted-grasp-break-torque",
        type=_optional_positive_float,
        default=30.0,
        metavar="NM|none",
        help="PhysX weld break torque in newton-metres; use 'none' to disable (default: 30)",
    )
    parser.add_argument(
        "--assisted-grasp-weld",
        choices=("rigid", "compliant"),
        default="rigid",
        help=(
            "How a held object is attached to the palm: rigid (fixed joint with the break limits above, "
            "default) or compliant (6-DOF spring that saturates at the break force/torque instead of "
            "snapping, hand-object collisions filtered while held; carries small objects and lets a tube "
            "slide off its peg)"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-weld-stiffness",
        type=float,
        default=3000.0,
        metavar="N/M",
        help="Linear stiffness of the compliant weld (default: 3000)",
    )
    parser.add_argument(
        "--assisted-grasp-weld-angular-stiffness",
        type=float,
        default=20.0,
        metavar="NM/RAD",
        help="Angular stiffness of the compliant weld (default: 20)",
    )
    parser.add_argument(
        "--object-depenetration-velocity",
        type=float,
        default=OBJECT_MAX_DEPENETRATION_VELOCITY,
        metavar="M/S",
        help=(
            "With --assisted-grasp: cap on how fast PhysX pushes an object out of a penetrating hand or table "
            f"(default: {OBJECT_MAX_DEPENETRATION_VELOCITY:g}). 0.3 keeps a thin object (sharpening stone) from being "
            "flung away when a finger presses on it"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-window",
        type=float,
        default=0.3,
        metavar="S",
        help=(
            "How long the weld rule must hold without interruption before the object is welded (default: 0.3 s). "
            "A 6 mm ball bearing stays pinched for 0.1 to 0.23 s at a time: use 0.1 for the ball-bearing tasks"
        ),
    )
    parser.add_argument(
        "--pinky-follows-ring",
        type=float,
        default=0.0,
        metavar="W",
        help=(
            "Blend the robot's pinky flexion toward the ring finger's: (1 - W) pinky + W ring (default 0: off). For EMG "
            "fingers, which decode the ring best and the pinky worst: 0.25 lowered the pinky error on the 2026-11-16 "
            "EMG teleop takes, 0.75 and 1.0 raised it"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-release-rule",
        choices=("digits", "mean"),
        default="digits",
        help=(
            "How opening the hand releases a held object. digits (default): once fewer than two grasping digits stay "
            "near their weld-time flexion, i.e. nearly every grasping digit must open. mean: once the grasping digits' "
            "mean opening reaches --assisted-grasp-release-margin; use it with EMG fingers, which open little and the "
            "thumb and pinky least. The G key releases at once in either case"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-release-margin",
        type=float,
        default=0.25,
        metavar="RAD",
        help="How far (rad, mean over a digit's flexion joints) a digit must open from its weld-time command (default: 0.25)",
    )
    parser.add_argument(
        "--assisted-grasp-criterion",
        choices=("contact_opposition", "friction_closure"),
        default="contact_opposition",
        help=(
            "Rule that allows a weld: contact_opposition (thumb touching and two opposing contact normals, "
            "default) or friction_closure (thumb pad, closure under Coulomb friction, enough normal force "
            "for the object's weight, grasping digits commanded past their contact)"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-mu",
        type=float,
        default=0.5,
        help="friction_closure: Coulomb friction coefficient (default 0.5, the PhysX default material)",
    )
    parser.add_argument(
        "--assisted-grasp-weight-factor",
        type=float,
        default=2.0,
        help="friction_closure: k in mu * (F_thumb + F_opp) >= k * m * g on the window mean (default 2)",
    )
    parser.add_argument(
        "--assisted-grasp-force-floor",
        type=float,
        default=0.5,
        metavar="N",
        help="friction_closure: minimum window-mean normal force on the thumb and on the opposing side (default 0.5 N)",
    )
    parser.add_argument(
        "--assisted-grasp-squeeze-delta-rad",
        type=float,
        default=0.03,
        help=(
            "friction_closure: minimum window-mean (target - measured) flexion of each grasping digit "
            "(default 0.03 rad, provisional until tuned on glove debug traces)"
        ),
    )
    parser.add_argument(
        "--assisted-grasp-squeeze-bias-rad",
        type=float,
        default=0.05,
        help="Closing bias added to measured grasp-finger joints while welded (default: 0.05 rad)",
    )
    parser.add_argument(
        "--visualize-arm-markers",
        "--visualize-arm-workspace",
        dest="visualize_arm_markers",
        action="store_true",
        help=(
            "Start the independently toggleable commanded-target and measured-EEF XYZ frames visible "
            "(--visualize-arm-workspace is a deprecated alias)"
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Single-task step limit; 0 runs until interrupted",
    )
    parser.add_argument(
        "--engage-after",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Engage (as SPACE would) this long after each task is ready; the only way to engage "
            "in a headless run"
        ),
    )
    parser.add_argument(
        "--steps-per-task",
        type=int,
        default=3600,
        help="Fixed duration for every activity selected through --subscale",
    )
    parser.add_argument("--maximum-frame-age", type=float, default=0.25)
    parser.add_argument(
        "--stale-frame-policy",
        choices=("error", "hold"),
        default="error",
        help=(
            "Error on a stale selected component, or hold the robot until fresh tracking resumes; "
            "native hand/EMG recording remains strict"
        ),
    )
    parser.add_argument("--initial-frame-timeout", type=float, default=10.0)
    parser.add_argument(
        "--tracking-yaw-deg",
        type=float,
        default=0.0,
        help="Rotate tracking translation and orientation about world Z before anchoring",
    )
    parser.add_argument(
        "--position-sensitivity",
        type=float,
        default=1.5,
        help="Scale tracked wrist translation about the engagement anchor (default: 1.5)",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=1.0,
        help=(
            "Seconds between wrist telemetry lines while engaged (tracker quality, motion since "
            "anchor, target-EEF error, frame age, loop Hz, env.step time); 0 disables them (default: 1.0)"
        ),
    )
    parser.add_argument(
        "--no-score",
        action="store_true",
        help="Disable the ARAT 0-3 scorer (scoring is on by default during teleoperation)",
    )
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[3] / "outputs" / "arat_results"),
        help="Base directory for per-item and per-session ARAT result JSON files",
    )
    return parser


def _print_catalog(catalog: AratTaskCatalog) -> None:
    for subscale, activities in catalog.subscales.items():
        print(f"{subscale} ({len(activities)} tasks)")
        for activity in activities:
            task = catalog.tasks[activity]
            print(f"  {activity}: {task.label} [layout={task.layout}]")


def _effective_manus_hand_motion(selection: TrackingSelection) -> str:
    """Raw-skeleton root motion requested from Core.

    The root only matters when MANUS supplies a wrist (selected or record-only);
    it must then follow the Ultimate. Otherwise every joint is re-expressed
    wrist-locally and the mode has no observable effect, so the SDK default is
    requested.
    """

    return "tracker" if "manus" in selection.wrist_sources else "auto"


def _manus_core_calibration(args, selection: TrackingSelection):
    """The measured Core-world calibration, or the built-in default for a wrist role."""

    if args.manus_core_calibration is not None:
        return args.manus_core_calibration
    if "manus" in selection.wrist_sources:
        return ManusCoreCalibration.default()
    return None


def _manus_rigid_transform(translation, rotation_xyzw, *, option: str) -> RigidTransform | None:
    """Combine the launcher's split translation/rotation options into one transform."""

    if translation is None and rotation_xyzw is None:
        return None
    try:
        return RigidTransform(
            (0.0, 0.0, 0.0) if translation is None else translation,
            (0.0, 0.0, 0.0, 1.0) if rotation_xyzw is None else rotation_xyzw,
        )
    except ValueError as error:
        raise SystemExit(f"Invalid {option}: {error}") from error


def _manus_haptic_config(args):
    from dex_teleop.omnigibson.haptics import HapticConfig

    try:
        return HapticConfig(
            minimum_force_n=args.manus_haptics_min_force,
            maximum_force_n=args.manus_haptics_max_force,
            minimum_amplitude=args.manus_haptics_min_amplitude,
            smoothing=args.manus_haptics_smoothing,
            update_hz=args.manus_haptics_rate,
            grasp_hold_amplitude=args.manus_haptics_grasp_hold,
            grasp_pulse_s=args.manus_haptics_grasp_pulse,
        )
    except ValueError as error:
        raise SystemExit(f"Invalid --manus-haptics-* options: {error}") from error


def _resolve_tracking_selection(args) -> TrackingSelection:
    """Resolve the component-level source flags without an implicit fallback."""

    return TrackingSelection(
        hand_source=args.hand_source or DEFAULT_TRACKING_SOURCE,
        wrist_source=args.wrist_source or DEFAULT_TRACKING_SOURCE,
        record_hand_sources=tuple(dict.fromkeys(args.record_hand_source)),
        record_wrist_sources=tuple(dict.fromkeys(args.record_wrist_source)),
    )


def _vive_tracker_to_wrist(args) -> RigidTransform:
    if args.vive_tracker_to_wrist_translation is None and args.vive_tracker_to_wrist_rotation_xyzw is None:
        return default_tracker_to_wrist(args.hand)
    default = default_tracker_to_wrist(args.hand)
    try:
        return RigidTransform(
            default.translation
            if args.vive_tracker_to_wrist_translation is None
            else args.vive_tracker_to_wrist_translation,
            (0.0, 0.0, 0.0, 1.0)
            if args.vive_tracker_to_wrist_rotation_xyzw is None
            else args.vive_tracker_to_wrist_rotation_xyzw,
        )
    except ValueError as error:
        raise SystemExit(f"Invalid --vive-tracker-to-wrist-*: {error}") from error


def _validate_arm_selection(arm: AratArm, tasks, args) -> None:
    """Reject a start pose the arm does not have, and tasks it cannot reach from where it stands."""

    for task in tasks:
        names = arm.reset_pose_names(task)
        if args.reset_pose not in names:
            raise SystemExit(
                f"--reset-pose {args.reset_pose} is not a start pose of arm {arm.key!r} for {task.activity}; "
                f"choose one of: {', '.join(names)}"
            )
    if arm.stances is None:
        return
    unreachable = []
    for task in tasks:
        reach = task_reach(arm, task)
        print(f"Arm {arm.key} reach, {reach.describe()}")
        if not reach.reachable:
            unreachable.append(task.activity)
    if unreachable and not args.allow_unreachable:
        raise SystemExit(
            f"Arm {arm.key!r} cannot do: {', '.join(unreachable)} from its stance in arat/arms.yaml (see the "
            "margins above and docs/tianji-arat.md). Use the Franka for these, or pass --allow-unreachable to "
            "load the scene anyway."
        )


def _validate_dexemg_vive_selection(args, selection: TrackingSelection) -> None:
    """Reject unused or unsafe dexemg / glove-free VIVE options before Kit starts."""

    if "dexemg" in selection.wrist_sources or "vive_ultimate" in selection.articulation_sources:
        raise SystemExit("dexemg supplies fingers only and vive supplies the wrist only")
    dexemg_selected = "dexemg" in selection.articulation_sources
    vive_selected = "vive_ultimate" in selection.wrist_sources
    if not dexemg_selected and not getattr(args, "emg_bridge", False) and (
        args.dexemg_host != "127.0.0.1"
        or args.dexemg_port != 8765
        or args.dexemg_startup_timeout != 30.0
        or args.dexemg_stale_timeout != 1.0
    ):
        raise SystemExit("--dexemg-* options require --hand-source dexemg (or --record-hand-source dexemg) or --emg-bridge")
    if not vive_selected and (
        args.vive_tracker_id is not None
        or args.vive_tracker_to_wrist_translation is not None
        or args.vive_tracker_to_wrist_rotation_xyzw is not None
        or args.vive_tracker_stale_timeout != 1.0
    ):
        raise SystemExit("--vive-tracker-* options require --wrist-source vive_ultimate (or --record-wrist-source vive_ultimate)")
    if dexemg_selected:
        if args.hand != "right":
            raise SystemExit("The dexemg decoder serves a right hand only")
        if getattr(args, "emg", False) and not getattr(args, "emg_bridge", False):
            raise SystemExit(
                "--emg records the band through its own Bluetooth connection, but the dexemg bridge already "
                "owns it; use --emg-bridge to record the EMG through the bridge"
            )
        for name in ("dexemg_startup_timeout", "dexemg_stale_timeout"):
            value = getattr(args, name)
            if not math.isfinite(value) or value <= 0:
                raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if vive_selected:
        if not args.vive_tracker_id:
            raise SystemExit(
                "--wrist-source vive_ultimate needs --vive-tracker-id (the Ultimate's serial as VIVE Hub lists it)"
            )
        if not math.isfinite(args.vive_tracker_stale_timeout) or args.vive_tracker_stale_timeout <= 0:
            raise SystemExit("--vive-tracker-stale-timeout must be positive")
        _vive_tracker_to_wrist(args)


def _validate_manus_selection(args, selection: TrackingSelection) -> None:
    """Reject unsafe or unused MANUS option combinations before Kit starts."""

    _validate_dexemg_vive_selection(args, selection)
    if args.retargeter == "joint":
        from dex_teleop.retargeting.joint import joint_retargeter_problem

        problem = joint_retargeter_problem(
            selection.hand_source,
            manus_backend=args.manus_backend,
            hand_model=args.hand_model,
            hand_side=args.hand,
        )
        if problem is not None:
            raise SystemExit(problem)
    if getattr(args, "contact_pull", False) and args.retargeter != "joint":
        raise SystemExit("--contact-pull requires --retargeter joint")
    joint_table = getattr(args, "joint_table", None)
    if joint_table is not None:
        if args.retargeter != "joint":
            raise SystemExit("--joint-table requires --retargeter joint")
        if not Path(joint_table).expanduser().is_file():
            raise SystemExit(f"--joint-table {joint_table}: no such file")
    retarget_config = getattr(args, "retarget_config", None)
    if retarget_config is not None:
        if args.retargeter != "adaptive":
            raise SystemExit("--retarget-config requires --retargeter adaptive (the default)")
        if not Path(retarget_config).expanduser().is_file():
            raise SystemExit(f"--retarget-config {retarget_config}: no such file")

    manus_selected = (
        "manus" in selection.articulation_sources or "manus" in selection.wrist_sources
    )
    manus_only_options = (
        args.manus_bridge,
        args.manus_calibration,
        args.manus_core_calibration,
        args.manus_core_host,
        args.manus_expected_tracker_id,
        args.manus_expected_tracker_user_id,
        args.manus_settings_dir,
        args.manus_log_dir,
        args.manus_tracker_to_wrist_translation,
        args.manus_tracker_to_wrist_rotation_xyzw,
        args.manus_tracker_to_casing_translation,
        args.manus_tracker_to_casing_rotation_xyzw,
    )
    if (
        any(option is not None for option in manus_only_options)
        or args.manus_mode != "integrated"
        or args.manus_tracker_feed != "none"
        or args.manus_haptics
        or args.manus_loopback_only
        or args.manus_tracker_diagnostics is not None
        or args.manus_tracker_stale_timeout != 0.25
        or args.manus_connect_timeout != 15
        or args.manus_glove_timeout != 15
        or args.manus_reconnect_timeout != 15
        or args.manus_discovery_wait != 1
    ) and not manus_selected:
        raise SystemExit(
            "MANUS mode, backend, bridge, host, tracker-feed, haptics, calibration, "
            "settings, log, and timeout options require a selected or record-only MANUS source"
        )
    if args.manus_bridge is not None and args.manus_backend != "native":
        raise SystemExit("--manus-bridge names a C++ sidecar; it requires --manus-backend native")
    if args.manus_backend != "python" and (args.manus_tracker_feed != "none" or args.manus_haptics):
        raise SystemExit(
            "--manus-tracker-feed and --manus-haptics need the MANUS Core 3.2 Python SDK; "
            "use --manus-backend python"
        )
    if args.manus_tracker_feed != "none" and args.manus_mode != "integrated":
        raise SystemExit(
            "--manus-tracker-feed reads the VIVE Ultimate on this Linux host and requires "
            "--manus-mode integrated; Remote Core supplies its own trackers"
        )
    if args.manus_mode == "integrated" and (
        args.manus_core_host is not None or args.manus_loopback_only
    ):
        raise SystemExit(
            "--manus-core-host and --manus-loopback-only require --manus-mode remote"
        )
    manus_wrist_selected = "manus" in selection.wrist_sources
    if args.manus_core_calibration is not None and not manus_wrist_selected:
        raise SystemExit(
            "--manus-core-calibration maps the MANUS wrist into the robot frame and "
            "requires a selected or record-only MANUS wrist source"
        )
    if args.manus_tracker_feed != "none" and not manus_wrist_selected:
        raise SystemExit(
            "--manus-tracker-feed supplies the MANUS wrist; select or record "
            "--wrist-source manus (or --record-wrist-source manus)"
        )
    if manus_wrist_selected and args.manus_mode != "remote" and args.manus_tracker_feed == "none":
        raise SystemExit(
            "A MANUS wrist source needs a tracker: --manus-tracker-feed vive_ultimate "
            "(VIVE Hub for Linux, Integrated) or --manus-mode remote (MANUS Core on Windows); "
            "Integrated without a feed remains the gloves-only fallback"
        )
    if manus_wrist_selected and args.manus_tracker_diagnostics is False:
        raise SystemExit(
            "A MANUS wrist source requires tracker monitoring; "
            "--no-manus-tracker-diagnostics is unsafe"
        )
    if manus_wrist_selected:
        try:
            calibration = (
                ManusCoreCalibration.default()
                if args.manus_core_calibration is None
                else ManusCoreCalibration.load(args.manus_core_calibration)
            )
            wrist_calibration = calibration.wrist(args.hand)
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(
                f"Invalid MANUS wrist calibration for {args.hand}: {error}"
            ) from error
        if args.manus_expected_tracker_id is None:
            raise SystemExit(
                "A MANUS wrist source requires --manus-expected-tracker-id"
                + (
                    " (the Ultimate's serial as VIVE Hub shows it)"
                    if args.manus_tracker_feed == "vive_ultimate"
                    else ""
                )
            )
        if args.manus_expected_tracker_user_id is None and args.manus_tracker_feed == "none":
            raise SystemExit(
                "A MANUS wrist source requires --manus-expected-tracker-user-id"
            )
        if (
            args.manus_expected_tracker_user_id is not None
            and args.manus_expected_tracker_user_id < 0
        ):
            raise SystemExit("--manus-expected-tracker-user-id must be non-negative")
        if (
            wrist_calibration.tracker_id is not None
            and wrist_calibration.tracker_id != args.manus_expected_tracker_id
        ):
            raise SystemExit(
                "The calibration tracker_id audit metadata must match "
                "--manus-expected-tracker-id"
            )


def _create_worker(
    args,
    selection: TrackingSelection,
    articulation_frame_transform: ArticulationFrameTransform | None,
) -> MultiSourceTrackingWorker:
    """Build the unstarted tracking worker; also the child-process factory."""

    return MultiSourceTrackingWorker(
        sources=_create_tracking_sources(args, selection),
        articulation_source=selection.hand_source,
        wrist_source=selection.wrist_source,
        retargeter=create_hand_retargeter(
            args.retargeter,
            args.hand_model,
            hand_side=args.hand,
            joint_table=getattr(args, "joint_table", None),
            contact_pull=bool(getattr(args, "contact_pull", False)),
            retarget_config=getattr(args, "retarget_config", None),
        ),
        handedness=Handedness(args.hand),
        record_articulation_sources=selection.record_hand_sources,
        record_wrist_sources=selection.record_wrist_sources,
        fuser=HandObservationFuser(
            maximum_skew_seconds=args.maximum_source_skew,
            interpolate_wrist=True,
            articulation_to_wrist=articulation_frame_transform,
        ),
        retargeter_name=args.retargeter,
        retarget_once_per_snapshot=args.retarget_once_per_step,
    )


def _create_tracking_sources(args, selection: TrackingSelection) -> dict[str, object]:
    """Construct each physical source once even when it serves several roles."""

    sources: dict[str, object] = {}
    if "dexemg" in selection.articulation_sources:
        sources["dexemg"] = DexemgArticulationSource(
            args.dexemg_host,
            args.dexemg_port,
            startup_timeout=args.dexemg_startup_timeout,
            stale_timeout=args.dexemg_stale_timeout,
            handedness=args.hand,
        )
    if "vive_ultimate" in selection.wrist_sources:
        sources["vive_ultimate"] = ViveUltimateWristSource(
            args.vive_ultimate_socket,
            tracker_id=args.vive_tracker_id,
            frame=args.vive_ultimate_frame,
            handedness=args.hand,
            tracker_to_wrist=_vive_tracker_to_wrist(args),
            stale_timeout=args.vive_tracker_stale_timeout,
        )
    if "quest" in selection.articulation_sources or "quest" in selection.wrist_sources:
        sources["quest"] = HTSSource(
            host=args.host, port=args.port, protocol=args.protocol
        )
    if "manus" in selection.articulation_sources or "manus" in selection.wrist_sources:
        calibration_arguments = {
            f"{args.hand}_calibration": args.manus_calibration,
        }
        sources["manus"] = ManusIntegratedSource(
            bridge_executable=args.manus_bridge,
            sdk_root=args.manus_sdk_root,
            backend=args.manus_backend,
            mode=args.manus_mode,
            core_host=args.manus_core_host,
            loopback_only=args.manus_loopback_only,
            hand_motion=_effective_manus_hand_motion(selection),
            tracker_diagnostics=args.manus_tracker_diagnostics,
            startup_timeout=args.manus_startup_timeout,
            connect_timeout=args.manus_connect_timeout,
            glove_timeout=args.manus_glove_timeout,
            reconnect_timeout=args.manus_reconnect_timeout,
            discovery_wait=args.manus_discovery_wait,
            required_handedness=args.hand,
            settings_dir=args.manus_settings_dir,
            log_dir=args.manus_log_dir,
            core_calibration=_manus_core_calibration(args, selection),
            require_tracker_for_wrist="manus" in selection.wrist_sources,
            tracker_stale_timeout=args.manus_tracker_stale_timeout,
            expected_tracker_id=args.manus_expected_tracker_id,
            expected_tracker_user_id=args.manus_expected_tracker_user_id,
            tracker_feed=args.manus_tracker_feed,
            vive_ultimate_socket=args.vive_ultimate_socket,
            vive_ultimate_frame=args.vive_ultimate_frame,
            wrist_composition=args.manus_wrist_composition,
            tracker_to_wrist=_manus_rigid_transform(
                args.manus_tracker_to_wrist_translation,
                args.manus_tracker_to_wrist_rotation_xyzw,
                option="--manus-tracker-to-wrist-*",
            ),
            tracker_to_casing=_manus_rigid_transform(
                args.manus_tracker_to_casing_translation,
                args.manus_tracker_to_casing_rotation_xyzw,
                option="--manus-tracker-to-casing-*",
            ),
            haptics=args.manus_haptics,
            **calibration_arguments,
        )
    return sources


def _file_fingerprint(path: str | Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    value = Path(path).expanduser()
    if not value.is_file():
        return {"file": value.name, "sha256": "unavailable"}
    return {
        "file": value.name,
        "sha256": hashlib.sha256(value.read_bytes()).hexdigest(),
    }


def _manus_sdk_metadata(args) -> dict[str, object]:
    """Which SDK and sidecar served MANUS, for the recording's provenance."""

    requested_root = str(Path(args.manus_sdk_root).expanduser())
    if args.manus_backend == "python":
        try:
            resolved_sdk_root = str(discover_manus_python_sdk(args.manus_sdk_root))
        except SourceUnavailableError:
            resolved_sdk_root = "installed manus_sdk package or unavailable"
        from dex_teleop.tracking import manus_python_bridge

        bridge = _file_fingerprint(manus_python_bridge.__file__)
    else:
        try:
            resolved_sdk_root = str(
                discover_manus_sdk(args.manus_sdk_root, mode=args.manus_mode).root
            )
        except SourceUnavailableError:
            resolved_sdk_root = "unavailable"
        bridge = _file_fingerprint(
            args.manus_bridge or default_manus_bridge_path(args.manus_mode)
        )
    return {
        "backend": args.manus_backend,
        "requested_sdk_root": requested_root,
        "resolved_sdk_root": resolved_sdk_root,
        "bridge": bridge,
    }


def _tracking_metadata_inputs(worker) -> dict[str, object]:
    """Read the source facts recording metadata needs, where the sources live."""

    sources = worker.sources
    articulation_to_wrist = getattr(
        getattr(worker, "fuser", None), "articulation_to_wrist", None
    )
    selected_articulation_source = getattr(worker, "articulation_source", None)
    same_callback_pairing = (
        selected_articulation_source in sources
        and worker.wrist_source in sources
        and sources[selected_articulation_source] is sources[worker.wrist_source]
        and callable(
            getattr(sources[selected_articulation_source], "drain_hand_tracking", None)
        )
    )
    manus_keys = {*worker.articulation_streams, *worker.wrist_streams} & {"manus", "dexemg", "vive_ultimate"}
    return {
        "recording_metadata": {
            key: sources[key].recording_metadata() for key in manus_keys
        },
        "same_callback_pairing": same_callback_pairing,
        "articulation_to_wrist": (
            None if articulation_to_wrist is None else articulation_to_wrist.as_mapping()
        ),
    }


def _set_hand_tracking_metadata(
    session: HandTrackingRecordingSession, worker, args
) -> None:
    """Attach reproducibility metadata without recording proprietary calibration contents."""

    inputs = worker.query(_tracking_metadata_inputs)

    for key, stream_id in worker.articulation_streams.items():
        metadata: dict[str, object] = {"registry_key": key}
        if key == "quest":
            metadata.update(
                {
                    "provider": "Quest Hand Tracking Streamer",
                    "endpoint": f"{args.protocol}://{args.host}:{args.port}",
                }
            )
        elif key == "manus":
            metadata.update(
                {
                    **inputs["recording_metadata"][key],
                    **_manus_sdk_metadata(args),
                    "glove_calibration": _file_fingerprint(args.manus_calibration),
                    "core_calibration_file": _file_fingerprint(
                        args.manus_core_calibration
                    ),
                }
            )
        elif key == "dexemg":
            metadata.update(inputs["recording_metadata"][key])
        session.set_stream_metadata(stream_id, metadata)

    for key, stream_id in worker.wrist_streams.items():
        metadata = {"registry_key": key}
        if key == "quest":
            metadata.update(
                {
                    "provider": "Quest Hand Tracking Streamer",
                    "endpoint": f"{args.protocol}://{args.host}:{args.port}",
                }
            )
        elif key == "manus":
            metadata.update(inputs["recording_metadata"][key])
            metadata.update(
                {
                    "glove_calibration": _file_fingerprint(args.manus_calibration),
                    "core_calibration_file": _file_fingerprint(
                        args.manus_core_calibration
                    ),
                }
            )
        elif key == "vive_ultimate":
            metadata.update(inputs["recording_metadata"][key])
        session.set_stream_metadata(stream_id, metadata)
    same_callback_pairing = inputs["same_callback_pairing"]
    session.set_stream_metadata(
        worker.control_wrist_stream,
        {
            "provider": (
                "same-callback identity pairing"
                if same_callback_pairing
                else "timestamp synchronizer"
            ),
            "native_stream": worker.wrist_streams[worker.wrist_source],
            "maximum_skew_seconds": (
                0.0 if same_callback_pairing else args.maximum_source_skew
            ),
            "interpolation": (
                "none; exact source frame/time identity"
                if same_callback_pairing
                else "linear position and quaternion SLERP"
            ),
            "articulation_to_wrist": inputs["articulation_to_wrist"],
            "articulation_to_wrist_file": _file_fingerprint(
                args.articulation_wrist_calibration
            ),
        },
    )

    suffix = {
        "dexpilot": f"{args.hand_model}_{args.hand}_dexpilot.yaml",
        "joint": f"{args.hand_model}_joint.yaml",
    }.get(args.retargeter, f"{args.hand_model}.yaml")
    config_path = (
        Path(__file__).resolve().parents[1] / "retargeting" / "configs" / suffix
    )
    if args.retargeter == "joint" and getattr(args, "joint_table", None):
        config_path = Path(args.joint_table).expanduser()
    session.set_stream_metadata(
        worker.retargeting_stream,
        {
            "backend": args.retargeter,
            "contact_pull": bool(getattr(args, "contact_pull", False)),
            "hand_model": args.hand_model,
            "handedness": args.hand,
            "configuration": _file_fingerprint(config_path),
            "operator_configuration": _file_fingerprint(getattr(args, "retarget_config", None)),
        },
    )


def build_environment_config(
    task: AratTask,
    *,
    view_only: bool = False,
    assisted_grasp: bool = False,
    reset_pose: str = DEFAULT_RESET_POSE,
    arm: AratArm | None = None,
) -> dict:
    """Build an environment from the selected version-1 saved scene.

    ``arm`` selects the robot (default: the Franka at the pose saved with the task instance). An arm
    with its own placement stands at that base pose, which also replaces the presampled robot pose
    BehaviorTask applies at reset.
    """

    arm = ARAT_ARMS.arm() if arm is None else arm
    base_pose = arm.base_pose(task)
    scene_file = get_task_scene_data(
        task,
        include_task_metadata=not view_only,
        robot_name=arm.robot_name,
        robot_pose=(
            None
            if base_pose is None
            else {"position": list(base_pose.position), "orientation": list(base_pose.orientation_xyzw)}
        ),
        # Where this arm's stance puts the apparatus on the table (None: as saved, the Franka's layout).
        layout=arm.layout(task),
    )
    robot_pose = (
        None if view_only else scene_file["metadata"]["task"]["robot_poses"]["robot"][0]
    )
    camera_rig = load_camera_rig(task.camera_rig)
    camera_layout = "view_only" if view_only else "teleop"
    # Sharing Kit's main viewport prevents VisionSensor from creating an
    # undocked window per camera. The configured layout assigns them below.
    viewport_name = None if os.environ.get("OMNIGIBSON_HEADLESS") == "1" else "Viewport"
    external_sensors = build_camera_sensor_configs(
        camera_rig,
        camera_layout,
        robot_prim_path=arm.prim_path,
        viewport_name=viewport_name,
    )
    # The scene-frame cameras turn with a yawed stance (nothing changes for the Franka).
    arm.place_scene_cameras(task, external_sensors)
    config = {
        # OmniGibson's default rendering frequency is 30 Hz, so the action
        # period must be a multiple of 1 / 30 seconds.
        "env": {
            "action_frequency": 30.0,
            "automatic_reset": False,
            "external_sensors": external_sensors,
        },
        "scene": {
            "type": "Scene",
            "scene_file": scene_file,
            "use_floor_plane": True,
            "floor_plane_visible": True,
            "floor_plane_color": [0.5, 0.5, 0.5],
            "use_skybox": True,
            "include_robots": False,
        },
        "objects": [],
        "robots": []
        if view_only
        else [
            {
                **arm.robot_identity(),
                "position": list(robot_pose["position"]),
                "orientation": list(robot_pose["orientation"]),
                "grasping_direction": "upper",
                # Assisted mode enables OmniGibson's weld machinery and its state
                # serialization (recordings/replay); the launcher's supervisor makes the
                # grasp/release decisions, so the built-in handling stays disabled.
                "grasping_mode": "assisted" if assisted_grasp else "physical",
                "disable_grasp_handling": assisted_grasp,
                "obs_modalities": ["rgb"],
                "action_normalize": False,
                "fixed_base": True,
                "self_collisions": False,
                "reset_joint_pos": arm.reset_joint_positions(task, reset_pose),
                "controller_config": {
                    arm.arm_controller: {
                        "name": "InverseKinematicsController",
                        "mode": "absolute_pose",
                        "command_input_limits": None,
                        "command_output_limits": None,
                    },
                    arm.gripper_controller: {
                        "name": "MultiFingerGripperController",
                        "mode": "independent",
                        "motor_type": "position",
                        "inverted": False,
                        "command_input_limits": None,
                        "command_output_limits": None,
                    },
                },
            }
        ],
        "task": {"type": "DummyTask"}
        if view_only
        else {
            "type": "BehaviorTask",
            "activity_name": task.activity,
            "activity_definition_id": 0,
            "activity_instance_id": 0,
            "predefined_problem": None,
            "online_object_sampling": False,
            "use_presampled_robot_pose": True,
            "highlight_task_relevant_objects": False,
            "termination_config": {"max_steps": 50000},
            "reward_config": {"r_potential": 1.0},
            "include_obs": False,
        },
    }
    return config


def _validate_loaded_apparatus(env, task: AratTask) -> None:
    if task.subscale == "gross_movement":
        mannequin = env.scene.object_registry("name", "mannequin")
        if (
            mannequin is None
            or mannequin.category != "mannequin"
            or mannequin.model != "nphsfp"
        ):
            raise RuntimeError(
                "ARAT gross-movement scene did not load mannequin/nphsfp"
            )
        # The saved gross-movement layout contains only the mannequin, but the
        # normal teleoperation path adds the intended robot to the live scene.
        allowed_names = {"mannequin", *(robot.name for robot in env.robots)}
        unexpected = set(env.scene.object_registry.get_dict("name")).difference(
            allowed_names
        )
        if unexpected:
            raise RuntimeError(
                f"ARAT gross-movement scene loaded unexpected objects: {sorted(unexpected)}"
            )
        return
    table = env.scene.object_registry("name", "table")
    if table is None or table.category != "breakfast_table" or table.model != "nvoqyl":
        raise RuntimeError("ARAT scene did not load the resized breakfast_table/nvoqyl")
    box = env.scene.object_registry("name", "arat_box")
    if box is None or box.category != "arat_box" or box.model != "aratbx":
        raise RuntimeError("ARAT scene did not load the articulated arat_box/aratbx")


# Cap for how fast PhysX resolves penetration on graspable objects (m/s). A welded object
# can be dragged inside static geometry; without a cap the accumulated penetration converts
# into an enormous ejection velocity the moment the weld releases.
OBJECT_MAX_DEPENETRATION_VELOCITY = 3.0


def _limit_depenetration_velocity(
    env, maximum: float = OBJECT_MAX_DEPENETRATION_VELOCITY
) -> list[str]:
    """Author physxRigidBody:maxDepenetrationVelocity on every dynamic scene object."""

    import omnigibson as og
    import omnigibson.lazy as lazy

    limited = []
    with og.sim.editing_usd():
        for obj in env.scene.objects:
            if (
                obj in env.robots
                or getattr(obj, "fixed_base", False)
                or getattr(obj, "kinematic_only", False)
            ):
                continue
            links = getattr(obj, "links", None) or {}
            touched = False
            for link in links.values():
                api = lazy.pxr.PhysxSchema.PhysxRigidBodyAPI(link.prim)
                if not api:
                    continue
                api.CreateMaxDepenetrationVelocityAttr().Set(float(maximum))
                touched = True
            if touched:
                limited.append(obj.name)
    return limited


def _reset_arat_box(env) -> None:
    """Match the articulated-box setup used by run_hand_teleop_hts_arat.py."""

    box = env.scene.object_registry("name", "arat_box")
    if box is None:
        return
    box.joints["front_cover_joint"].friction = 20.0
    for joint in box.joints.values():
        joint.set_pos(0.0)
        joint.set_vel(0.0)


def _show_robot_end_effectors(robot) -> None:
    """Restore end-effector visuals hidden by OmniGibson during robot initialization."""

    for arm_name in robot.arm_names:
        robot.links[robot.eef_link_names[arm_name]].visible = True


def _hide_skybox_from_camera() -> None:
    """Keep the prior setup's dome lighting while rendering a black background."""

    import omnigibson as og
    import omnigibson.lazy as lazy

    skybox = og.sim.skybox
    if skybox is None:
        return
    dome_prim = skybox.light_link.prim
    with og.sim.editing_usd():
        attr = dome_prim.GetAttribute("visibleInPrimaryRay")
        if not attr:
            attr = dome_prim.CreateAttribute(
                "visibleInPrimaryRay", lazy.pxr.Sdf.ValueTypeNames.Bool
            )
        attr.Set(False)


def _create_and_dock_camera_viewport(
    name: str,
    camera_path: str,
    dock_position,
    dock_ratio: float,
    resolution: tuple[int, int],
    dock_parent_name: str = "DockSpace",
    fill_frame: bool = False,
):
    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.utils.ui_utils import dock_window

    viewports = {
        viewport.name: viewport
        for viewport in lazy.omni.kit.viewport.window.get_viewport_window_instances()
    }
    viewport = viewports.get(name)
    if viewport is None:
        with og.sim.editing_usd():
            viewport = lazy.omni.kit.viewport.utility.create_viewport_window(name=name)
        og.sim.render()

    dock_window(
        space=lazy.omni.ui.Workspace.get_window(dock_parent_name),
        name=viewport.name,
        location=dock_position,
        ratio=dock_ratio,
    )
    viewport.viewport_api.set_active_camera(camera_path)
    _set_viewport_resolution(viewport, resolution, fill_frame=fill_frame)
    og.sim.render()
    return viewport


def _set_viewport_resolution(
    viewport, resolution: tuple[int, int], *, fill_frame: bool
) -> None:
    """Keep Kit's viewport widget and backing render texture on the same aspect ratio."""

    # ViewportAPI.set_texture_resolution() changes Hydra's backing texture but
    # leaves ViewportWidget.full_resolution at the window's initial 1280x720.
    # ImageWithProvider then continues presenting a 16:9 image even when Hydra
    # renders a square texture. Drive the widget so both pieces are updated.
    viewport.viewport_api.fill_frame = False
    viewport.viewport_widget.fill_frame = False
    viewport.viewport_widget.resolution = resolution
    if fill_frame:
        viewport.viewport_widget.fill_frame = True
        viewport.viewport_api.fill_frame = True


def _window_name(window) -> str:
    """Return the Kit workspace name for a viewport or an ``omni.ui.Window``."""

    name = getattr(window, "name", None) or getattr(window, "title", None)
    if not name:
        raise RuntimeError(f"Cannot resolve Kit window name for {window!r}")
    return name


def _set_workspace_windows_visible(
    window_names: tuple[str, ...], visible: bool
) -> None:
    """Show or hide named Kit windows and allow its dock tree to reflow."""

    import omnigibson as og
    import omnigibson.lazy as lazy

    for name in window_names:
        window = lazy.omni.ui.Workspace.get_window(name)
        if window is not None:
            window.visible = visible
            og.app.update()


def _create_and_dock_empty_window(
    name: str,
    dock_position,
    dock_ratio: float,
    dock_parent_name: str,
):
    """Create a blank reserved panel in a YAML-defined viewport slot."""

    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.utils.ui_utils import dock_window

    window = lazy.omni.ui.Window(name, width=320, height=240)
    with window.frame:
        lazy.omni.ui.Rectangle(style={"background_color": 0xFF111111})
    dock_window(
        space=lazy.omni.ui.Workspace.get_window(dock_parent_name),
        name=window.title,
        location=dock_position,
        ratio=dock_ratio,
    )
    og.sim.render()
    return window


def _camera_layout_panel_dock(
    env,
    panel_id: str,
    *,
    default_parent: str,
    default_position: str,
    default_ratio: float,
) -> tuple[str, str, float]:
    """Resolve a utility-panel dock target from the active camera layout."""

    panel = getattr(env, "_arat_camera_layout", {}).get("panels", {}).get(panel_id, {})
    dock = panel.get("dock", {})
    parent = dock.get("parent", default_parent)
    layout_windows = getattr(env, "_arat_camera_windows", {})
    if parent in layout_windows:
        parent = _window_name(layout_windows[parent])
    return (
        parent,
        dock.get("position", default_position),
        float(dock.get("ratio", default_ratio)),
    )


def _configure_camera_layout(
    env, camera_rig_name: str, layout_name: str, robot=None
) -> None:
    """Apply one YAML viewport layout and register its camera-cycle keys."""

    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.macros import gm
    from omnigibson.utils.ui_utils import KeyboardEventHandler

    camera_rig = load_camera_rig(camera_rig_name)
    layout = camera_rig.layout(layout_name)
    fill_viewports = layout.get("workspace", {}).get("fill_viewports", False)
    sensors = env.external_sensors or {}
    camera_ids = layout_camera_ids(camera_rig, layout_name)
    expected = {camera_rig.camera(camera_id)["sensor_name"] for camera_id in camera_ids}
    missing = expected.difference(sensors)
    if missing:
        raise RuntimeError(f"ARAT camera layout is missing sensors: {sorted(missing)}")

    camera_paths = {
        camera_id: sensors[camera_rig.camera(camera_id)["sensor_name"]].prim_path
        for camera_id in camera_ids
    }
    apply_camera_lens_models(camera_rig, sensors, camera_ids)
    for camera_id in camera_ids:
        parent = camera_rig.camera(camera_id)["parent"]
        if parent["frame"] != "robot_link":
            continue
        if robot is None:
            raise RuntimeError(
                f"Camera {camera_id!r} requires a robot but layout {layout_name!r} has none"
            )
        expected_parent = robot.links[parent["link"]].prim_path
        if not camera_paths[camera_id].startswith(f"{expected_parent}/"):
            raise RuntimeError(
                f"ARAT camera {camera_id!r} is not parented to {parent['link']}: {camera_paths[camera_id]}"
            )

    env._arat_camera_layout = layout
    env._arat_camera_rig_name = camera_rig_name
    env._arat_camera_windows = {}
    if gm.HEADLESS:
        return

    if robot is None:
        main_viewport = og.sim.viewer_camera._viewport
    else:
        # Normal teleoperation launches without OmniGibson's viewer-camera
        # sensor. Reuse Kit's initially hidden main viewport directly so no
        # default-camera render product or startup view remains active.
        viewports = {
            viewport.name: viewport
            for viewport in lazy.omni.kit.viewport.window.get_viewport_window_instances()
        }
        main_viewport = viewports.get("Viewport")
        if main_viewport is None:
            raise RuntimeError("ARAT camera layout could not find Kit's main Viewport")
        with og.sim.editing_usd():
            main_viewport.visible = True

    main_camera_id = layout["viewports"]["main"]["camera"]
    main_calibration = camera_rig.calibration(main_camera_id)
    main_viewport.viewport_api.set_active_camera(camera_paths[main_camera_id])
    _set_viewport_resolution(
        main_viewport,
        (main_calibration["image_width"], main_calibration["image_height"]),
        fill_frame=fill_viewports,
    )

    camera_viewports = {"main": main_viewport}
    layout_windows = {"main": main_viewport}
    empty_windows = {}
    pending_viewports = {
        viewport_id: viewport
        for viewport_id, viewport in layout["viewports"].items()
        if viewport_id != "main"
    }
    dock_positions = {
        "left": lazy.omni.ui.DockPosition.LEFT,
        "right": lazy.omni.ui.DockPosition.RIGHT,
        "top": lazy.omni.ui.DockPosition.TOP,
        "bottom": lazy.omni.ui.DockPosition.BOTTOM,
    }
    while pending_viewports:
        configured = []
        for viewport_id, viewport_config in pending_viewports.items():
            dock = viewport_config["dock"]
            dock_parent = dock["parent"]
            if dock_parent != "DockSpace" and dock_parent not in layout_windows:
                continue
            dock_parent_name = (
                "DockSpace"
                if dock_parent == "DockSpace"
                else _window_name(layout_windows[dock_parent])
            )
            if viewport_config.get("empty", False):
                window = _create_and_dock_empty_window(
                    name=viewport_config["window_name"],
                    dock_position=dock_positions[dock["position"]],
                    dock_ratio=dock["ratio"],
                    dock_parent_name=dock_parent_name,
                )
                empty_windows[viewport_id] = window
            else:
                camera_id = viewport_config["camera"]
                calibration = camera_rig.calibration(camera_id)
                window = _create_and_dock_camera_viewport(
                    name=viewport_config["window_name"],
                    camera_path=camera_paths[camera_id],
                    dock_position=dock_positions[dock["position"]],
                    dock_ratio=dock["ratio"],
                    resolution=(
                        calibration["image_width"],
                        calibration["image_height"],
                    ),
                    dock_parent_name=dock_parent_name,
                    fill_frame=fill_viewports,
                )
                camera_viewports[viewport_id] = window
            layout_windows[viewport_id] = window
            configured.append(viewport_id)
        if not configured:
            raise RuntimeError(
                f"Camera layout {layout_name!r} has cyclic viewport docking dependencies"
            )
        for viewport_id in configured:
            del pending_viewports[viewport_id]

    env._arat_camera_viewports = camera_viewports
    env._arat_camera_windows = layout_windows
    env._arat_empty_camera_windows = empty_windows
    toggle_descriptions = []
    for toggle in layout.get("toggles", []):
        key_name = toggle["key"].upper()
        keyboard_key = getattr(lazy.carb.input.KeyboardInput, key_name, None)
        if keyboard_key is None:
            raise RuntimeError(
                f"Camera layout {layout_name!r} uses unsupported keyboard key {key_name!r}"
            )
        viewport = camera_viewports[toggle["viewport"]]
        cycle = tuple(toggle["cameras"])
        state = {"index": 0, "last_toggle": float("-inf")}

        def cycle_camera(
            *,
            _viewport=viewport,
            _viewport_id=toggle["viewport"],
            _cycle=cycle,
            _state=state,
            _key=key_name,
        ):
            now = time.monotonic()
            if now - _state["last_toggle"] < CAMERA_TOGGLE_DEBOUNCE_SECONDS:
                return
            _state["last_toggle"] = now
            _state["index"] = (_state["index"] + 1) % len(_cycle)
            camera_id = _cycle[_state["index"]]
            calibration = camera_rig.calibration(camera_id)
            _viewport.viewport_api.set_active_camera(camera_paths[camera_id])
            _set_viewport_resolution(
                _viewport,
                (calibration["image_width"], calibration["image_height"]),
                fill_frame=fill_viewports,
            )
            print(f"Camera {_viewport_id} [{_key}]: {camera_id}")

        KeyboardEventHandler.add_keyboard_callback(keyboard_key, cycle_camera)
        toggle_descriptions.append(
            f"{key_name} cycles {toggle['viewport']} ({' / '.join(cycle)})"
        )

    for _ in range(3):
        og.sim.render()
    print(f"Camera layout ready: {camera_rig_name}/{layout_name}")
    if toggle_descriptions:
        print("Camera controls: " + "; ".join(toggle_descriptions))


ARAT_OVERLAY_RECENT_EVENTS = 3
_ARAT_OVERLAY_COLOR_RUNNING = 0xFF00E5FF  # ABGR: yellow
_ARAT_OVERLAY_COLOR_FINAL = 0xFF00FF00  # green
_ARAT_OVERLAY_COLOR_WAITING = 0xFFCCCCCC  # light grey


def _create_goal_status_ui(env, *, show_arat_score: bool = False):
    """Create a JoyLo-style overlay for the task's BDDL goals and, optionally, the ARAT scorer.

    Returns ``(window, goal_labels, arat_labels)``; ``arat_labels`` is a dict with
    ``status`` and ``events`` labels, or ``None`` when the scorer is off or headless.
    """

    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.macros import gm

    goal_conditions = env.task.activity_natural_language_goal_conditions
    if gm.HEADLESS:
        return None, [], None

    main_viewport = env._arat_camera_viewports["main"]
    main_viewport.dock_tab_bar_visible = False
    og.sim.render()
    overlay_window = lazy.omni.ui.Window(
        main_viewport.name,
        width=0,
        height=0,
        flags=lazy.omni.ui.WINDOW_FLAGS_NO_TITLE_BAR
        | lazy.omni.ui.WINDOW_FLAGS_NO_SCROLLBAR
        | lazy.omni.ui.WINDOW_FLAGS_NO_RESIZE,
    )
    labels = []
    arat_labels = None
    with overlay_window.frame:
        with lazy.omni.ui.ZStack():
            lazy.omni.ui.Spacer()
            with lazy.omni.ui.VStack(
                alignment=lazy.omni.ui.Alignment.LEFT_TOP, spacing=0
            ):
                lazy.omni.ui.Spacer(height=50)
                for condition in goal_conditions:
                    with lazy.omni.ui.HStack(height=20):
                        lazy.omni.ui.Spacer(width=50)
                        label = lazy.omni.ui.Label(
                            condition,
                            alignment=lazy.omni.ui.Alignment.LEFT_CENTER,
                            style={
                                "color": 0xFF0000FF,
                                "font_size": 25,
                                "margin": 0,
                                "padding": 0,
                                ":selected": {"color": 0xFF00FF00},
                            },
                        )
                        labels.append(label)
                if show_arat_score:
                    lazy.omni.ui.Spacer(height=16)
                    arat_labels = {}
                    for key, font_size in _ARAT_OVERLAY_FONT_SIZE.items():
                        with lazy.omni.ui.HStack(height=font_size + 4):
                            lazy.omni.ui.Spacer(width=50)
                            arat_labels[key] = lazy.omni.ui.Label(
                                "",
                                alignment=lazy.omni.ui.Alignment.LEFT_CENTER,
                                style={
                                    "color": _ARAT_OVERLAY_COLOR_WAITING,
                                    "font_size": font_size,
                                    "margin": 0,
                                    "padding": 0,
                                },
                            )
    og.sim.render()
    return overlay_window, labels, arat_labels


def _format_arat_events(events) -> str:
    return "   ".join(f"t={event.t:.1f}s {event.name}" for event in events)


_ARAT_OVERLAY_FONT_SIZE = {"status": 24, "events": 18}


def _set_arat_overlay(arat_labels, status: str, events: str, color: int) -> None:
    if arat_labels is None:
        return
    arat_labels["status"].text = status
    arat_labels["status"].style = {
        "color": color,
        "font_size": _ARAT_OVERLAY_FONT_SIZE["status"],
        "margin": 0,
        "padding": 0,
    }
    arat_labels["events"].text = events


def _arat_overlay_waiting(arat_labels, activity: str, time_limit_s: float) -> None:
    _set_arat_overlay(
        arat_labels,
        f"ARAT {activity}: press SPACE to start ({time_limit_s:.0f} s engaged-time limit)",
        "",
        _ARAT_OVERLAY_COLOR_WAITING,
    )


def _arat_overlay_running(arat_labels, activity: str, arat_trace, recent_events) -> None:
    if arat_labels is None or arat_trace is None:
        return
    reasons = arat_trace.get("score_reasons") or []
    reason_text = ", ".join(reasons) if reasons else "on track for 3"
    _set_arat_overlay(
        arat_labels,
        f"ARAT {activity}: t={arat_trace['task_time_s']:.1f}s  provisional "
        f"{arat_trace['provisional_score']}/3 ({reason_text})",
        _format_arat_events(recent_events),
        _ARAT_OVERLAY_COLOR_RUNNING,
    )


def _arat_overlay_final(arat_labels, result, recent_events) -> None:
    if arat_labels is None:
        return
    if result.completed and result.t_complete is not None:
        outcome = f"completed at t={result.t_complete:.1f}s"
    elif result.completed:
        outcome = "completed (with flaw)"
    else:
        outcome = f"not completed within {result.elapsed:.1f}s"
    reason_text = f" ({', '.join(result.reasons)})" if result.reasons else ""
    _set_arat_overlay(
        arat_labels,
        f"ARAT {result.activity}: FINAL {result.score}/3, {outcome}{reason_text}",
        _format_arat_events(recent_events),
        _ARAT_OVERLAY_COLOR_FINAL,
    )


def _update_goal_status_labels(labels, goal_status) -> None:
    """Color satisfied BDDL goals green and unsatisfied goals red."""

    for index in goal_status["satisfied"]:
        if 0 <= index < len(labels):
            labels[index].selected = True
    for index in goal_status["unsatisfied"]:
        if 0 <= index < len(labels):
            labels[index].selected = False


def _reset_goal_status_labels(labels) -> None:
    for label in labels:
        label.selected = False


def default_recording_path(task: AratTask) -> Path:
    return DEFAULT_RECORDING_ROOT / f"{task.activity}.hdf5"


def recording_staging_path(
    output_path: str | Path, *, process_id: int | None = None
) -> Path:
    """Return a same-directory temporary path suitable for atomic publication."""

    output_path = Path(output_path)
    process_id = os.getpid() if process_id is None else process_id
    return output_path.with_name(f".{output_path.name}.{process_id}.in_progress")


def _may_publish_task_recording(
    primary_error: BaseException | None, evaluation_episodes: list[list[dict]]
) -> bool:
    """Whether a task's staging file may replace the destination recording.

    Every environment reset opens an empty episode before any step, so a task
    that fails before the operator engages has an OG trajectory with no steps.
    Retain that diagnostic staging file without replacing a prior valid
    recording at the destination.
    """

    return primary_error is None or any(evaluation_episodes)


def _finalize_recording(
    recording_env,
    staging_path: Path,
    output_path: Path,
    evaluation_episodes: list[list[dict]] | None = None,
    hand_pose_episodes: list[list[HumanHandPoseSample]] | None = None,
    action_timing_episodes: list[list[ActionTimingSample]] | None = None,
    assisted_grasp_episodes: list[list[dict]] | None = None,
    assisted_grasp_config: dict | None = None,
    emg_session: EmgSession | None = None,
    hand_tracking_session: HandTrackingRecordingSession | None = None,
    publish: bool = True,
    arm_record: dict | None = None,
    failed_episodes: set[int] | None = None,
) -> None:
    """Close and augment the HDF5 file, then optionally publish it atomically."""

    recording_env.save_data()
    if arm_record is not None:
        write_arm_provenance(staging_path, arm_record)
    if failed_episodes is not None:
        from dex_teleop.omnigibson.episode_labels import write_episode_labels

        write_episode_labels(staging_path, failed_episodes)
    if evaluation_episodes is not None:
        write_evaluation_episodes(staging_path, evaluation_episodes)
    if hand_pose_episodes is not None:
        write_hand_pose_episodes(staging_path, hand_pose_episodes)
    if action_timing_episodes is not None:
        write_action_timing_episodes(staging_path, action_timing_episodes)
    if assisted_grasp_episodes is not None:
        if assisted_grasp_config is None:
            raise RuntimeError(
                "Assisted-grasp episodes require their recorded configuration"
            )
        write_assisted_grasp_episodes(
            staging_path, assisted_grasp_episodes, assisted_grasp_config
        )
    if hand_tracking_session is not None:
        hand_tracking_session.close()
        hand_tracking_session.write(staging_path)
    if emg_session is not None:
        emg_session.close()
        # The EMG sidecar streams from launch; keep only what lies inside the recording (from the first SPACE).
        merge_emg_recording(staging_path, emg_session.output_path, trim_to_recording=True)
    if publish:
        os.replace(staging_path, output_path)
    if emg_session is not None:
        emg_session.remove_staging_file()
    if publish:
        print(f"Recording saved: {output_path}")
    else:
        print(f"Incomplete recording retained without publication: {staging_path}")


def _run_viewer(
    task: AratTask, step_limit: int, *, shutdown: GracefulShutdown | None = None
) -> None:
    import omnigibson as og

    print(
        f"\nLoading {task.activity}: {task.label} (scene: {get_task_scene_path(task).name})"
    )
    env = og.Environment(configs=build_environment_config(task, view_only=True))
    if shutdown is not None:
        shutdown.install()
    env.reset()
    _validate_loaded_apparatus(env, task)
    _reset_arat_box(env)
    _hide_skybox_from_camera()
    _configure_camera_layout(env, task.camera_rig, "view_only")
    print(
        "Scene viewer ready; use the configured camera toggle keys or Ctrl+C to exit."
    )
    steps = 0
    while (step_limit <= 0 or steps < step_limit) and not (
        shutdown is not None and shutdown.requested
    ):
        og.sim.step()
        steps += 1


def _source_diagnostics_for_snapshot(worker, snapshot):
    """Return legacy raw diagnostics only when one source produced both components."""

    source = getattr(worker, "source", None)
    if source is None:
        # Multi-source workers attach them when publishing the snapshot.
        return snapshot.source_diagnostics
    diagnostics_for_frame = getattr(source, "diagnostics_for_frame", None)
    return (
        None if diagnostics_for_frame is None else diagnostics_for_frame(snapshot.frame)
    )


def _reset_and_wait_for_tracking(worker, timeout: float, *, context: str):
    """Reset state and require every configured control/comparison stream.

    ``MultiSourceTrackingWorker.wait_for_first`` deliberately includes
    record-only roles in its readiness condition. Keeping this boundary in the
    launcher prevents a task or reset episode from starting with an incomplete
    MANUS/Quest comparison.
    """

    worker.reset()
    try:
        return worker.wait_for_first(timeout)
    except SourceUnavailableError as error:
        raise SourceUnavailableError(f"{context}: {error}") from error


def _attach_recording_and_wait(worker, session, timeout: float):
    """Attach the native-rate collector, then wait for the first sample fused after it.

    Attaching is a worker boundary like a reset: the snapshot and the stream
    receipts published before it are discarded so nothing acquired earlier can
    land in the new session. The control loop's ``check_stream_freshness`` runs
    right after engagement, so without this wait it would see no post-boundary
    receipt yet and fail every role with "has not produced a sample".
    """

    worker.set_recording_session(session)
    try:
        return worker.wait_for_first(timeout)
    except SourceUnavailableError as error:
        raise SourceUnavailableError(
            f"Tracking did not resume after attaching the recorder: {error}"
        ) from error


def _run_task(
    task: AratTask,
    worker: TrackingRetargetingWorker | MultiSourceTrackingWorker | ProcessTrackingWorker,
    args,
    step_limit: int,
    *,
    enable_score: bool = False,
    placeholder_goals: bool = True,
    results_dir: Path | None = None,
    shutdown: GracefulShutdown | None = None,
    emg_session: EmgSession | None = None,
):
    import torch as th
    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.envs import HDF5CollectionWrapper
    from omnigibson.macros import gm
    from omnigibson.utils.ui_utils import KeyboardEventHandler

    from dex_teleop.omnigibson.sharpa_adapter import (
        SharpaActionAdapter,
        SharpaAdapterConfig,
    )

    arm = ARAT_ARMS.arm(args.arm)
    print(f"\nLoading {task.activity}: {task.label} (layout: {task.layout}; arm: {arm.key})")
    env = og.Environment(
        configs=build_environment_config(
            task,
            assisted_grasp=args.assisted_grasp,
            reset_pose=args.reset_pose,
            arm=arm,
        )
    )
    if shutdown is not None:
        shutdown.install()
    recording_path = (
        Path(args.recording_path).expanduser()
        if args.recording_path
        else default_recording_path(task)
    )
    staging_path = recording_staging_path(recording_path)
    # This is the same state/action trajectory wrapper used by JoyLo. ARAT
    # does not instantiate OmniGibson's viewer-camera sensor, so leave its
    # viewport optimization disabled and keep the custom camera layout.
    recording_env = HDF5CollectionWrapper(
        env=env,
        output_path=str(staging_path),
        viewport_camera_path=None,
        only_successes=False,
        flush_every_n_traj=1,
        keep_checkpoint_rollback_data=True,
    )
    env = recording_env
    print(f"Recording teleoperation to {recording_path} (staging: {staging_path.name})")
    evaluation_episodes = []
    failed_episodes: set[int] = set()  # episodes the operator ended with F (reset + marked failed)
    assisted_grasp_episodes = [] if args.assisted_grasp_debug else None
    assisted_grasp_config = None
    grasp_config = None
    if args.assisted_grasp:
        from dex_teleop.omnigibson.assisted_grasp import AssistedGraspConfig

        grasp_config = AssistedGraspConfig(
            frozen_squeeze_bias_rad=args.assisted_grasp_squeeze_bias_rad,
            weld_break_force=args.assisted_grasp_break_force,
            weld_break_torque=args.assisted_grasp_break_torque,
            weld_mode=args.assisted_grasp_weld,
            grasp_window_s=args.assisted_grasp_window,
            release_rule=args.assisted_grasp_release_rule,
            release_open_margin_rad=args.assisted_grasp_release_margin,
            compliant_stiffness_n_per_m=args.assisted_grasp_weld_stiffness,
            compliant_angular_stiffness_nm_per_rad=args.assisted_grasp_weld_angular_stiffness,
            criterion=args.assisted_grasp_criterion,
            friction_mu=args.assisted_grasp_mu,
            friction_weight_factor=args.assisted_grasp_weight_factor,
            friction_force_floor_n=args.assisted_grasp_force_floor,
            friction_squeeze_delta_rad=args.assisted_grasp_squeeze_delta_rad,
        )
        if args.assisted_grasp_debug:
            from dex_teleop.omnigibson.assisted_grasp_trace import (
                assisted_grasp_config_dict,
            )

            assisted_grasp_config = assisted_grasp_config_dict(grasp_config)
    hand_pose_episodes = (
        [] if args.record_hand_poses or emg_session is not None else None
    )
    action_timing_episodes = [] if emg_session is not None else None
    hand_tracking_session = (
        HandTrackingRecordingSession()
        if args.record_hand_poses or emg_session is not None
        else None
    )
    # Native-rate streams are attached on the first SPACE of the task so nothing
    # is recorded before the operator deliberately starts.
    recording_started = False
    if hand_pose_episodes is not None:
        print("Recording action-aligned human hand poses under human_hand_pose/demo_N")
    if action_timing_episodes is not None:
        print(
            "Recording action and simulator clock boundaries under action_timing/demo_N"
        )
    emg_monitor = None
    arm_marker_visualizer = None
    grasp_trace_collector = None
    haptic_feedback = None
    primary_error: BaseException | None = None

    try:
        if hand_tracking_session is not None and not isinstance(
            worker, (MultiSourceTrackingWorker, ProcessTrackingWorker)
        ):
            raise RuntimeError(
                "Native-rate hand tracking requires MultiSourceTrackingWorker"
            )
        # The scene may load before the devices stream; SPACE waits for tracking
        # readiness, anchors, and starts recording. Only stale state from a
        # previous task is discarded here.
        worker.reset()
        env.reset()
        evaluation_episodes.append([])
        if assisted_grasp_episodes is not None:
            assisted_grasp_episodes.append([])
        if hand_pose_episodes is not None:
            hand_pose_episodes.append([])
        if action_timing_episodes is not None:
            action_timing_episodes.append([])
        _validate_loaded_apparatus(env, task)
        _reset_arat_box(env)
        _hide_skybox_from_camera()
        robot = env.robots[0]
        _show_robot_end_effectors(robot)
        # A yawed stance turns the operator's station with it: "forward" for the operator is
        # forward for the robot (0 for the Franka's saved pose).
        operator_yaw_deg = arm.operator_yaw_deg(task)
        tracking_yaw_half = math.radians(args.tracking_yaw_deg + operator_yaw_deg) / 2.0
        tracking_to_world_quaternion_xyzw = (
            0.0,
            0.0,
            math.sin(tracking_yaw_half),
            math.cos(tracking_yaw_half),
        )
        adapter = SharpaActionAdapter(
            robot,
            config=SharpaAdapterConfig(
                control_hz=30.0,
                position_sensitivity=args.position_sensitivity,
                pinky_follows_ring=args.pinky_follows_ring,
                tracking_to_world_quaternion_xyzw=tracking_to_world_quaternion_xyzw,
                # The Franka keeps the adapter's built-in clamp; another arm brings its own reach
                # sphere and height band (hand_bench.yaml wrist_bench.arms.<arm>.workspace).
                **(
                    {}
                    if arm.stances is None
                    else {
                        "shoulder_position": arm.workspace.shoulder_position,
                        "shoulder_reach": arm.workspace.shoulder_reach,
                        "minimum_z": arm.workspace.minimum_z,
                        "maximum_z": arm.workspace.maximum_z,
                    }
                ),
            ),
        )
        if arm.stances is not None:
            stance = arm.stance(task)
            print(
                f"Arm {arm.key}: stance {stance.name}, base at {list(stance.base.position)} yaw "
                f"{stance.base.yaw_deg:g} deg, reach {arm.workspace.shoulder_reach:g} m about the shoulder at "
                f"{list(arm.workspace.shoulder_position)} (base frame), z in "
                f"[{arm.workspace.minimum_z:g}, {arm.workspace.maximum_z:g}] m"
                + (
                    ""
                    if stance.layout is None
                    else f"; apparatus re-placed on the table for this stance: turned {stance.layout.yaw_deg:g} deg "
                    f"about {list(stance.layout.about)}, moved by {list(stance.layout.translation)} m"
                )
            )
        print(f"Wrist position sensitivity: {args.position_sensitivity:g}x")
        if args.tracking_yaw_deg or operator_yaw_deg:
            print(
                f"Tracking frame yaw: {args.tracking_yaw_deg + operator_yaw_deg:g} degrees"
                + (
                    f" (--tracking-yaw-deg {args.tracking_yaw_deg:g} + stance yaw {operator_yaw_deg:g}; "
                    "the scene cameras turn with the stance)"
                    if operator_yaw_deg
                    else ""
                )
            )
        telemetry = (
            WristTelemetry(args.telemetry_interval) if args.telemetry_interval > 0 else None
        )
        if telemetry is not None:
            print(
                f"Wrist telemetry every {args.telemetry_interval:g} s while engaged: tracker quality/health, "
                "motion since anchor, target-EEF error, frame age, loop Hz and env.step time"
            )
        if not gm.HEADLESS:
            from dex_teleop.omnigibson.workspace_visualization import (
                ArmPoseMarkerVisualizer,
            )

            marker_draw = (
                lazy.isaacsim.util.debug_draw._debug_draw.acquire_debug_draw_interface()
            )
            arm_marker_visualizer = ArmPoseMarkerVisualizer(
                marker_draw,
                target_visible=args.visualize_arm_markers,
                eef_visible=args.visualize_arm_markers,
            )
            initial_marker_state = "visible" if args.visualize_arm_markers else "hidden"
            print(
                f"Arm pose markers start {initial_marker_state}: target origin=magenta, measured EEF origin=cyan, "
                "with pose-oriented wrist rings and axes X=red/Y=green/Z=blue. "
                "Press T to toggle the target marker and E to toggle the EEF marker."
            )
        grasp_supervisor = None
        if args.assisted_grasp:
            from dex_teleop.arat.eval.hand_model import HandSemantics
            from dex_teleop.omnigibson.assisted_grasp import AssistedGraspSupervisor

            grasp_supervisor = AssistedGraspSupervisor(
                robot,
                HandSemantics.sharpa(args.hand),
                dt=1.0 / 30.0,  # the env's action period (action_frequency 30 Hz)
                config=grasp_config,
                announce=print,
            )
            print(
                "Assisted grasping enabled: thumb-involved opposing contacts weld the object to the "
                "hand; grasping digits then hold their pose until the hand opens past its grasp posture"
                if grasp_config.criterion == "contact_opposition"
                else "Assisted grasping enabled (friction_closure): a weld needs a thumb-pad contact, closure "
                f"under friction mu={grasp_config.friction_mu:g}, mu*(F_thumb+F_opp) >= "
                f"{grasp_config.friction_weight_factor:g}*m*g with each side >= "
                f"{grasp_config.friction_force_floor_n:g} N, and every grasping digit commanded "
                f">= {grasp_config.friction_squeeze_delta_rad:g} rad past its contact; release is unchanged"
            )
            from dex_teleop.omnigibson.assisted_grasp import describe_weld

            print(describe_weld(grasp_config))
            print(
                f"Assisted-grasp release: {grasp_config.release_rule} rule, open {grasp_config.release_open_margin_rad:g} rad"
                + (" (mean over the grasping digits)" if grasp_config.release_rule == "mean" else " (all but one grasping digit)")
                + "; G drops the held object"
            )
            limited = _limit_depenetration_velocity(env, args.object_depenetration_velocity)
            print(
                f"Capped depenetration velocity at {args.object_depenetration_velocity:g} m/s for: "
                f"{', '.join(limited) if limited else 'no dynamic objects'}"
            )
            if args.assisted_grasp_debug:
                from dex_teleop.omnigibson.assisted_grasp_trace import (
                    AssistedGraspTraceCollector,
                )

                grasp_trace_collector = AssistedGraspTraceCollector(
                    robot, grasp_supervisor
                )
                print(
                    "Recording assisted-grasp diagnostics under assisted_grasp/demo_N"
                )
        if args.manus_haptics:
            from dex_teleop.arat.eval.hand_model import HandSemantics
            from dex_teleop.omnigibson.haptics import (
                ContactHapticFeedback,
                ManusGloveHapticDevice,
            )

            if not getattr(worker, "haptic_sources", ()):
                raise RuntimeError(
                    "--manus-haptics requires a MANUS source constructed with haptics "
                    "(python backend); none of the tracking sources accepts vibrate commands"
                )
            haptic_config = _manus_haptic_config(args)
            haptic_feedback = ContactHapticFeedback(
                robot,
                HandSemantics.sharpa(args.hand).classify_link,
                ManusGloveHapticDevice(worker, endpoint=args.hand),
                arm=adapter.arm_name,
                endpoint=args.hand,
                config=haptic_config,
            )
            print(
                "MANUS haptics enabled: simulated fingertip contact drives the Metaglove Pro Haptic "
                f"actuators (thumb..pinky) from {haptic_config.minimum_force_n:g} N to "
                f"{haptic_config.maximum_force_n:g} N at up to {haptic_config.update_hz:g} Hz"
            )
        evaluator = None
        if enable_score:
            from dex_teleop.arat.eval.live import LiveAratEvaluator

            rubric = load_rubrics()[task.activity]
            evaluator = LiveAratEvaluator(env, robot, task, rubric)
            print(
                f"ARAT scoring enabled for {task.activity}: "
                f"{evaluator.config.time_limit_s:.0f}s engaged-time limit, <{evaluator.config.score3_time_s:.0f}s for a 3"
            )
        _configure_camera_layout(env, task.camera_rig, "teleop", robot)
        if emg_session is not None:
            from dex_teleop.emg.ui import create_emg_monitor

            if not args.no_emg_display:
                # JoyLo's viewport-only workspace hides these lower tabs. Bring
                # their shared dock back only when it has live EMG content.
                _set_workspace_windows_visible(("Content", "Console"), True)
                og.sim.render()
            default_emg_parent = (
                "DockSpace"
                if gm.HEADLESS
                else _window_name(env._arat_camera_viewports["main"])
            )
            emg_dock_parent, emg_dock_position, emg_dock_ratio = (
                _camera_layout_panel_dock(
                    env,
                    "emg",
                    default_parent=default_emg_parent,
                    default_position="right",
                    default_ratio=0.5,
                )
            )
            decoder_dock_parent, decoder_dock_position, decoder_dock_ratio = (
                _camera_layout_panel_dock(
                    env,
                    "decoder",
                    default_parent="OYMotion EMG",
                    default_position="bottom",
                    default_ratio=0.5,
                )
            )
            emg_monitor = create_emg_monitor(
                emg_session,
                dock_parent_name=emg_dock_parent,
                dock_position=emg_dock_position,
                dock_ratio=emg_dock_ratio,
                enabled=not args.no_emg_display,
                visualize_decoder=args.visualize_decoder,
                decoder_hand=args.hand,
                decoder_dock_parent_name=decoder_dock_parent,
                decoder_dock_position=decoder_dock_position,
                decoder_dock_ratio=decoder_dock_ratio,
            )
            env._arat_emg_monitor = emg_monitor
            if emg_monitor is not None:
                emg_monitor.update(force=True)
                og.sim.render()
        goal_status_window, goal_status_labels, arat_labels = _create_goal_status_ui(
            env, show_arat_score=evaluator is not None
        )
        goal_conditions = env.task.activity_natural_language_goal_conditions
        # Keep the Kit UI object alive for the full environment lifetime.
        env._arat_goal_status_window = goal_status_window
        recent_arat_events: deque = deque(maxlen=ARAT_OVERLAY_RECENT_EVENTS)
        if evaluator is not None:
            _arat_overlay_waiting(
                arat_labels, task.activity, evaluator.config.time_limit_s
            )
        reset_positions = th.tensor(
            arm.reset_joint_positions(task, args.reset_pose), dtype=th.float32
        )
        control = {
            "engaged": False,
            "anchor_after": None,
            "pending_command": None,
            "pending_marker_toggles": set(),
            "last_marker_toggle": {"target": float("-inf"), "eef": float("-inf")},
            # R fires on key press AND key repeat, and a reset takes seconds: repeats that arrive while
            # it runs, or right after, would reset again and leave a zero-step episode in the recording.
            "resetting": False,
            "last_reset_done": float("-inf"),
        }

        def start_recording():
            nonlocal recording_started
            if hand_tracking_session is None or recording_started:
                return
            _set_hand_tracking_metadata(hand_tracking_session, worker, args)
            _attach_recording_and_wait(
                worker, hand_tracking_session, args.initial_frame_timeout
            )
            hand_tracking_session.begin_episode()
            recording_started = True
            print(
                "Recording native-rate component streams and action provenance under hand_tracking"
            )

        def start_or_anchor():
            _reset_and_wait_for_tracking(
                worker,
                args.initial_frame_timeout,
                context="Tracking was not ready for engagement",
            )
            start_recording()
            adapter.request_anchor()
            if telemetry is not None:
                telemetry.reset()
            if arm_marker_visualizer is not None:
                arm_marker_visualizer.reset()
            control["engaged"] = True
            control["anchor_after"] = time.monotonic()
            print("Teleoperation engaged; the next fresh hand frame anchors the wrist")

        def reset():
            nonlocal previous_goal_status
            control["resetting"] = True
            control["engaged"] = False
            control["anchor_after"] = None
            # Establish the new source boundary before flushing the current OG
            # trajectory. If a selected or comparison stream is missing, the
            # existing episode remains action-aligned and can still finalize.
            _reset_and_wait_for_tracking(
                worker,
                args.initial_frame_timeout,
                context="Tracking was not ready for reset",
            )
            env.reset()
            evaluation_episodes.append([])
            if assisted_grasp_episodes is not None:
                assisted_grasp_episodes.append([])
            if hand_pose_episodes is not None:
                hand_pose_episodes.append([])
            if action_timing_episodes is not None:
                action_timing_episodes.append([])
            if hand_tracking_session is not None and recording_started:
                hand_tracking_session.begin_episode()
            robot.set_joint_positions(reset_positions)
            robot.keep_still()
            _show_robot_end_effectors(robot)
            _validate_loaded_apparatus(env, task)
            _reset_arat_box(env)
            if grasp_supervisor is not None:
                grasp_supervisor.reset()
            _reset_goal_status_labels(goal_status_labels)
            previous_goal_status = None
            if evaluator is not None:
                evaluator.reset()
                recent_arat_events.clear()
                _arat_overlay_waiting(
                    arat_labels, task.activity, evaluator.config.time_limit_s
                )
                print("ARAT scorer reset; the item restarts from zero task time")
            adapter.request_anchor()
            if telemetry is not None:
                telemetry.reset()
            if arm_marker_visualizer is not None:
                arm_marker_visualizer.reset()
            print("Robot reset; press SPACE to engage teleoperation")
            if control["pending_command"] == "reset":
                control["pending_command"] = None  # a repeat of the same key press, queued during the reset
            control["last_reset_done"] = time.monotonic()
            control["resetting"] = False

        def request_start_or_anchor():
            # Keyboard callbacks can run from inside env.step(). Defer mutations of
            # adapter and episode state until the current action has finished.
            control["pending_command"] = "start_or_anchor"

        def request_reset():
            if control["resetting"] or time.monotonic() - control["last_reset_done"] < RESET_KEY_DEBOUNCE_SECONDS:
                return
            control["pending_command"] = "reset"

        def request_release():
            control["pending_command"] = "release"

        def request_reset_failed():
            if control["resetting"] or time.monotonic() - control["last_reset_done"] < RESET_KEY_DEBOUNCE_SECONDS:
                return
            control["pending_command"] = "reset_failed"

        def request_marker_toggle(marker: str):
            now = time.monotonic()
            if now - control["last_marker_toggle"][marker] >= 0.5:
                control["last_marker_toggle"][marker] = now
                control["pending_marker_toggles"].add(marker)

        if not gm.HEADLESS:
            KeyboardEventHandler.add_keyboard_callback(
                lazy.carb.input.KeyboardInput.SPACE, request_start_or_anchor
            )
            KeyboardEventHandler.add_keyboard_callback(
                lazy.carb.input.KeyboardInput.R, request_reset
            )
            KeyboardEventHandler.add_keyboard_callback(
                lazy.carb.input.KeyboardInput.F, request_reset_failed
            )
            if grasp_supervisor is not None:
                KeyboardEventHandler.add_keyboard_callback(
                    lazy.carb.input.KeyboardInput.G, request_release
                )
            if arm_marker_visualizer is not None:
                KeyboardEventHandler.add_keyboard_callback(
                    lazy.carb.input.KeyboardInput.T,
                    lambda: request_marker_toggle("target"),
                )
                KeyboardEventHandler.add_keyboard_callback(
                    lazy.carb.input.KeyboardInput.E,
                    lambda: request_marker_toggle("eef"),
                )
        marker_keys = (
            "; press T/E to toggle target/EEF frames"
            if arm_marker_visualizer is not None
            else ""
        )
        recording_note = (
            " and start recording" if hand_tracking_session is not None else ""
        )
        print(
            f"Press SPACE to engage{recording_note} (SPACE again re-anchors); "
            f"press R to reset (F: reset and mark this episode failed)"
            f"{'; G drops the held object' if grasp_supervisor is not None else ''}{marker_keys}; Ctrl+C exits."
        )

        _freeze_loaded_heap()
        steps = 0
        logged_goal_termination = False
        previous_goal_status = None
        holding_stale_frame = False
        stale_hold_started = None
        last_stream_check = None  # when the recorded streams were last found fresh
        engage_at = None if args.engage_after is None else time.monotonic() + args.engage_after
        if engage_at is not None:
            print(f"Engaging automatically in {args.engage_after:g} s (--engage-after)")
        while (step_limit <= 0 or steps < step_limit) and not (
            shutdown is not None and shutdown.requested
        ):
            if engage_at is not None and time.monotonic() >= engage_at:
                engage_at = None
                if not control["engaged"] and control["pending_command"] is None:
                    control["pending_command"] = "start_or_anchor"
            pending_command = control["pending_command"]
            control["pending_command"] = None
            if pending_command == "reset":
                reset()
            elif pending_command == "release":
                if grasp_supervisor is not None and not grasp_supervisor.release_now():
                    print("G: nothing is held")
            elif pending_command == "reset_failed":
                episode = len(evaluation_episodes) - 1
                failed_episodes.add(episode)
                print(f"Episode demo_{episode} marked FAILED (kept in the file, labelled); resetting")
                reset()
            elif pending_command == "start_or_anchor":
                start_or_anchor()
            if arm_marker_visualizer is not None:
                pending_marker_toggles = control["pending_marker_toggles"]
                if "target" in pending_marker_toggles:
                    visible = arm_marker_visualizer.toggle_target()
                    print(f"Commanded target frame {'shown' if visible else 'hidden'}")
                if "eef" in pending_marker_toggles:
                    visible = arm_marker_visualizer.toggle_eef()
                    print(f"Measured EEF frame {'shown' if visible else 'hidden'}")
                pending_marker_toggles.clear()
            worker.check_health()
            if recording_started:
                # Native-rate comparison recordings are intentionally
                # loss-detecting: a record-only provider that stops updating
                # invalidates the run instead of silently truncating its stream.
                # An iteration that itself blocked for longer than the limit leaves this process behind
                # on the streams (a weld on the tube: 0.8-1.9 s); let it catch up before judging them.
                if (
                    last_stream_check is not None
                    and time.monotonic() - last_stream_check > args.maximum_frame_age
                ):
                    worker.wait_for_fresh_streams(args.maximum_frame_age, STREAM_CATCH_UP_SECONDS)
                worker.check_stream_freshness(args.maximum_frame_age)
                last_stream_check = time.monotonic()
            if emg_session is not None:
                emg_session.check_health()
            if not control["engaged"]:
                if haptic_feedback is not None and haptic_feedback.last_amplitudes.active:
                    haptic_feedback.reset()
                robot.set_joint_positions(reset_positions)
                robot.keep_still()
                og.sim.step()
                if (
                    arm_marker_visualizer is not None
                    and arm_marker_visualizer.update_due()
                ):
                    from omnigibson.utils import transform_utils as T

                    base_position, base_quaternion = robot.get_position_orientation()
                    eef_position, eef_quaternion = robot.eef_links[
                        adapter.arm_name
                    ].get_position_orientation()
                    eef_relative_position, eef_relative_quaternion = (
                        T.relative_pose_transform(
                            eef_position,
                            eef_quaternion,
                            base_position,
                            base_quaternion,
                        )
                    )
                    # While disengaged, holding the measured pose is the effective arm command.
                    arm_marker_visualizer.update(
                        target_position_robot=eef_relative_position.cpu().numpy(),
                        target_quaternion_robot_xyzw=eef_relative_quaternion.cpu().numpy(),
                        actual_position_world=eef_position.cpu().numpy(),
                        actual_quaternion_world_xyzw=eef_quaternion.cpu().numpy(),
                        base_position_world=base_position.cpu().numpy(),
                        base_quaternion_world_xyzw=base_quaternion.cpu().numpy(),
                    )
                if emg_monitor is not None:
                    emg_monitor.update()
                steps += 1
                continue
            snapshot = worker.snapshot()
            anchor_after = control["anchor_after"]
            if snapshot is not None:
                receipt_times = [snapshot.frame.receipt_timestamp]
                if snapshot.observation is not None:
                    receipt_times = [
                        snapshot.observation.articulation.receipt_timestamp,
                        snapshot.observation.wrist.receipt_timestamp,
                    ]
                frame_age = max(
                    time.monotonic() - receipt_time for receipt_time in receipt_times
                )
                if frame_age > args.maximum_frame_age:
                    if args.stale_frame_policy == "error":
                        # Preserve the worker's standard typed stale-frame exception and message.
                        worker.snapshot(maximum_age=args.maximum_frame_age)
                    if not holding_stale_frame:
                        LOGGER.warning(
                            "Selected hand observation is stale (%.3fs > %.3fs); holding until tracking resumes",
                            frame_age,
                            args.maximum_frame_age,
                        )
                        holding_stale_frame = True
                        stale_hold_started = time.monotonic()
                    if (
                        anchor_after is not None
                        and time.monotonic() - anchor_after > args.initial_frame_timeout
                    ):
                        raise RuntimeError(
                            f"No fresh {args.hand}-hand frame arrived within "
                            f"{args.initial_frame_timeout:.1f}s after anchoring"
                        )
                    robot.keep_still()
                    og.sim.step()
                    if emg_monitor is not None:
                        emg_monitor.update()
                    steps += 1
                    continue
                if holding_stale_frame:
                    assert stale_hold_started is not None
                    print(
                        f"Fresh tracking resumed after holding for {time.monotonic() - stale_hold_started:.3f}s"
                    )
                    holding_stale_frame = False
                    stale_hold_started = None
            if snapshot is None or (
                anchor_after is not None
                and snapshot.frame.receipt_timestamp <= anchor_after
            ):
                if (
                    anchor_after is not None
                    and time.monotonic() - anchor_after > args.initial_frame_timeout
                ):
                    raise RuntimeError(
                        f"No fresh {args.hand}-hand frame arrived within {args.initial_frame_timeout:.1f}s after anchoring"
                    )
                robot.keep_still()
                og.sim.step()
                if emg_monitor is not None:
                    emg_monitor.update()
                steps += 1
                continue
            control["anchor_after"] = None
            frozen_fingers = (
                grasp_supervisor.frozen_fingers
                if grasp_supervisor is not None
                else None
            )
            source_diagnostics = None
            if hand_pose_episodes is not None:
                source_diagnostics = _source_diagnostics_for_snapshot(worker, snapshot)
            action = adapter.action(snapshot, frozen_fingers=frozen_fingers)
            # Read this before env.step(): Kit keyboard callbacks are dispatched
            # while stepping and a re-anchor intentionally clears adapter state.
            action_diagnostics = adapter.last_wrist_diagnostics
            if action_diagnostics is None:
                raise RuntimeError(
                    "Sharpa adapter did not expose wrist diagnostics after building an action"
                )
            sim_time_before_s = float(og.sim.current_time)
            action_apply_monotonic_ns = time.monotonic_ns()
            _, _, terminated, truncated, info = env.step(action)
            step_return_monotonic_ns = time.monotonic_ns()
            sim_time_after_s = float(og.sim.current_time)
            if telemetry is not None:
                sample = telemetry.observe(
                    now=time.monotonic(),
                    wrist_position=snapshot.frame.wrist_position,
                    wrist_quaternion_xyzw=snapshot.frame.wrist_quaternion_xyzw,
                    frame_receipt_timestamp=snapshot.frame.receipt_timestamp,
                    wrist_provenance=(
                        None if snapshot.observation is None else snapshot.observation.wrist.provenance
                    ),
                    # Evaluated only when a line is due, so the simulator is not queried every step.
                    target_position_world=lambda: target_position_world(
                        action_diagnostics.filtered_position,
                        *(tensor.cpu().numpy() for tensor in robot.get_position_orientation()),
                    ),
                    eef_position_world=lambda: robot.eef_links[adapter.arm_name]
                    .get_position_orientation()[0]
                    .cpu()
                    .numpy(),
                    gate_decision=action_diagnostics.gate_decision,
                    step_seconds=(step_return_monotonic_ns - action_apply_monotonic_ns) / 1e9,
                    rate_limit_scale=action_diagnostics.tick_scale,
                )
                if sample is not None:
                    print(sample.format(task.activity))
            grasp_trace_step = None
            if grasp_trace_collector is not None:
                grasp_trace_step = grasp_trace_collector.capture_before_supervisor(
                    episode_step=len(assisted_grasp_episodes[-1]),
                    sim_time_before_s=sim_time_before_s,
                    sim_time_after_s=sim_time_after_s,
                    live_fingers=adapter.last_live_fingers,
                    measured_fingers=adapter.measured_fingers,
                    frozen_fingers=frozen_fingers,
                )
            if action_timing_episodes is not None:
                action_timing_episodes[-1].append(
                    ActionTimingSample(
                        action_apply_monotonic_ns=action_apply_monotonic_ns,
                        step_return_monotonic_ns=step_return_monotonic_ns,
                        sim_time_before_s=sim_time_before_s,
                        sim_time_after_s=sim_time_after_s,
                    )
                )
            if hand_pose_episodes is not None:
                hand_pose_episodes[-1].append(
                    HumanHandPoseSample.capture(snapshot.frame, source_diagnostics)
                )
            if hand_tracking_session is not None:
                selection = snapshot.action_selection()
                if selection is None:
                    raise RuntimeError(
                        "Multi-source snapshot is missing hand-tracking recording provenance"
                    )
                hand_tracking_session.append_action_selection(selection)
            marker_update_due = (
                arm_marker_visualizer is not None and arm_marker_visualizer.update_due()
            )
            if marker_update_due:
                from omnigibson.utils import transform_utils as T

                base_position, base_quaternion = robot.get_position_orientation()
                eef_position, eef_quaternion = robot.eef_links[
                    adapter.arm_name
                ].get_position_orientation()
                filtered_quaternion = T.axisangle2quat(
                    th.as_tensor(
                        action_diagnostics.filtered_axis_angle, dtype=th.float32
                    )
                )
                arm_marker_visualizer.update(
                    target_position_robot=action_diagnostics.filtered_position,
                    target_quaternion_robot_xyzw=filtered_quaternion.cpu().numpy(),
                    actual_position_world=eef_position.cpu().numpy(),
                    actual_quaternion_world_xyzw=eef_quaternion.cpu().numpy(),
                    base_position_world=base_position.cpu().numpy(),
                    base_quaternion_world_xyzw=base_quaternion.cpu().numpy(),
                )
            if grasp_supervisor is not None:
                grasp_supervisor.step(
                    adapter.last_live_fingers, adapter.measured_fingers
                )
            if haptic_feedback is not None:
                # Same contact view the assisted grasp uses; after the physics
                # step so the forces belong to the action just applied.
                haptic_feedback.step(
                    grasp_digits=None if grasp_supervisor is None else grasp_supervisor.holding_digits
                )
            if grasp_trace_step is not None:
                assisted_grasp_episodes[-1].append(
                    grasp_trace_collector.finish_after_supervisor(grasp_trace_step)
                )
            goal_status = info["done"]["goal_status"]
            _update_goal_status_labels(goal_status_labels, goal_status)
            if goal_status != previous_goal_status:
                print(
                    f"BDDL goals satisfied: {len(goal_status['satisfied'])}/"
                    f"{len(env.task.activity_natural_language_goal_conditions)}"
                )
                previous_goal_status = {
                    "satisfied": list(goal_status["satisfied"]),
                    "unsatisfied": list(goal_status["unsatisfied"]),
                }
            arat_trace = None
            new_events = ()
            if evaluator is not None:
                arat_snapshot = evaluator.step(engaged=True)
                if arat_snapshot is not None:
                    arat_trace = evaluator.evaluation_trace(arat_snapshot)
                new_events = evaluator.consume_new_events()
                recent_arat_events.extend(new_events)
                _arat_overlay_running(
                    arat_labels, task.activity, arat_trace, recent_arat_events
                )
            evaluation_episodes[-1].append(
                build_step_evaluation(goal_conditions, goal_status, arat_trace)
            )
            if emg_monitor is not None:
                emg_monitor.update()
            for event in new_events:
                detail = f" {event.detail}" if event.detail else ""
                print(f"[ARAT t={event.t:5.1f}s] {event.name}{detail}")
            if terminated and not logged_goal_termination:
                if placeholder_goals:
                    LOGGER.warning(
                        "%s uses the intentionally always-successful placeholder goal; termination is ignored",
                        task.activity,
                    )
                else:
                    # The scorer confirms completion (release + settle) before the item ends
                    print(
                        f"BDDL goal for {task.activity} satisfied; awaiting scorer confirmation"
                    )
                logged_goal_termination = True
            if truncated:
                raise RuntimeError(f"{task.activity} reached its BehaviorTask timeout")
            steps += 1
            if evaluator is not None:
                if evaluator.finished:
                    break

        if evaluator is None:
            return None
        result = evaluator.finalize()
        if arat_labels is not None:
            _arat_overlay_final(arat_labels, result, recent_arat_events)
            og.sim.render()
        print(format_item_summary(result))
        if results_dir is not None:
            result_path = write_item_result(result, results_dir)
            print(f"Wrote {result_path}")
        return result
    except BaseException as error:
        primary_error = error
        raise
    finally:
        gc.unfreeze()
        cleanup_errors: list[tuple[str, BaseException]] = []
        if haptic_feedback is not None:
            try:
                haptic_feedback.reset()  # leave the glove silent
            except BaseException as error:
                cleanup_errors.append(("MANUS haptics", error))
        for label, resource in (
            ("EMG monitor", emg_monitor),
            ("arm-marker visualizer", arm_marker_visualizer),
            ("assisted-grasp trace collector", grasp_trace_collector),
        ):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as error:
                cleanup_errors.append((label, error))

        recorder_error: BaseException | None = None
        recorder_detached = True
        if hand_tracking_session is not None and not recording_started:
            # SPACE was never pressed: nothing was attached, so there is no
            # native-rate recording to detach or write for this task.
            hand_tracking_session = None
        if hand_tracking_session is not None:
            try:
                worker.set_recording_session(None, timeout=10.0)
                hand_tracking_session.close()
            except BaseException as error:
                recorder_detached = False
                recorder_error = error

        finalization_error: BaseException | None = None
        if recorder_detached:
            try:
                _finalize_recording(
                    recording_env=recording_env,
                    staging_path=staging_path,
                    output_path=recording_path,
                    evaluation_episodes=evaluation_episodes,
                    hand_pose_episodes=hand_pose_episodes,
                    action_timing_episodes=action_timing_episodes,
                    assisted_grasp_episodes=assisted_grasp_episodes,
                    assisted_grasp_config=assisted_grasp_config,
                    emg_session=emg_session,
                    hand_tracking_session=hand_tracking_session,
                    publish=_may_publish_task_recording(
                        primary_error, evaluation_episodes
                    ),
                    arm_record=arm_provenance(arm, task, args.reset_pose),
                    failed_episodes=failed_episodes,
                )
            except BaseException as error:
                finalization_error = error
        else:
            # The native collector may still be mutating, so do not publish or
            # augment the file. Close OmniGibson's base HDF5 handle and retain
            # the staging file for diagnosis instead of leaking an open file.
            try:
                recording_env.save_data()
            except BaseException as error:
                finalization_error = error

        secondary_messages = [
            f"Could not close {label}: {error}" for label, error in cleanup_errors
        ]
        if recorder_error is not None:
            secondary_messages.append(
                f"Could not quiesce the hand-tracking recorder: {recorder_error}"
            )
        if finalization_error is not None:
            secondary_messages.append(
                f"Recording finalization also failed: {finalization_error}"
            )

        if primary_error is not None:
            for message in secondary_messages:
                primary_error.add_note(message)
                LOGGER.error(message)
        elif recorder_error is not None:
            failure = RuntimeError(
                f"Could not quiesce the hand-tracking recorder: {recorder_error}"
            )
            for message in secondary_messages:
                if message != str(failure):
                    failure.add_note(message)
            raise failure from recorder_error
        elif finalization_error is not None:
            for message in secondary_messages:
                if not message.startswith("Recording finalization also failed:"):
                    finalization_error.add_note(message)
            raise finalization_error
        elif cleanup_errors:
            failure = RuntimeError("Task resources failed to close cleanly")
            for message in secondary_messages:
                failure.add_note(message)
            raise failure from cleanup_errors[0][1]


def main(argv: list[str] | None = None) -> None:
    catalog = AratTaskCatalog()
    args, launch_config = parse_launch_arguments(
        _parser(catalog), argv, skip_for_flags=PRESET_SKIP_FLAGS
    )
    if args.emg_bridge:
        args.emg = True
    tracking_selection = _resolve_tracking_selection(args)
    if args.display == "decoder":
        args.visualize_decoder = True
    if args.list_tasks:
        _print_catalog(catalog)
        return
    if launch_config is not None:
        print(
            f"Launch config: {launch_config.path} "
            "(command-line flags override it; --no-config uses the built-in defaults)"
        )
    elif args.view_only and not args.no_config:
        print(
            "Launch config: not applied with --view-only (no tracking source or "
            "recording is constructed); only command-line flags are in effect"
        )
    if args.task is not None and args.subscale is not None:
        raise SystemExit(
            "--task and --subscale are mutually exclusive (check the launch config "
            "when only one of them was given on the command line)"
        )
    articulation_frame_transform = None
    if not args.view_only and args.articulation_wrist_calibration is not None:
        try:
            articulation_frame_transform = ArticulationFrameTransform.load(
                args.articulation_wrist_calibration
            )
        except (OSError, ValueError) as error:
            raise SystemExit(
                f"Invalid --articulation-wrist-calibration: {error}"
            ) from error
    if args.task is None and args.subscale is None:
        raise SystemExit("Specify --task or --subscale (or use --list-tasks)")
    if not args.view_only and args.hand_model != "sharpa":
        raise SystemExit(
            f"Landmark retargeting supports {args.hand_model}, but initial OmniGibson execution supports only Sharpa"
        )
    if not args.view_only and args.hand != "right":
        raise SystemExit(
            "Initial OmniGibson execution supports only the right-hand Sharpa robot"
        )
    if (
        args.steps < 0
        or args.steps_per_task <= 0
        or not math.isfinite(args.maximum_frame_age)
        or args.maximum_frame_age <= 0
        or not math.isfinite(args.initial_frame_timeout)
        or args.initial_frame_timeout <= 0
        or not math.isfinite(args.maximum_source_skew)
        or args.maximum_source_skew < 0
        or not math.isfinite(args.manus_startup_timeout)
        or args.manus_startup_timeout <= 0
        or args.manus_connect_timeout < 0
        or args.manus_glove_timeout < 0
        or args.manus_reconnect_timeout < 0
        or args.manus_discovery_wait <= 0
        or not math.isfinite(args.manus_tracker_stale_timeout)
        or args.manus_tracker_stale_timeout <= 0
        or not math.isfinite(args.tracking_yaw_deg)
        or not math.isfinite(args.position_sensitivity)
        or args.position_sensitivity <= 0
        or not math.isfinite(args.telemetry_interval)
        or args.telemetry_interval < 0
        or (
            args.engage_after is not None
            and (not math.isfinite(args.engage_after) or args.engage_after < 0)
        )
        or not math.isfinite(args.assisted_grasp_squeeze_bias_rad)
        or args.assisted_grasp_squeeze_bias_rad < 0
    ):
        raise SystemExit(
            "Step limits, source/frame timeouts, MANUS timeouts, tracking skew/yaw, position sensitivity, "
            "telemetry interval, or assisted-grasp squeeze bias are invalid (single-task --steps, the telemetry "
            "interval, and the squeeze bias may be 0)"
        )

    tasks = catalog.resolve(args.task, args.subscale)
    if args.camera_rig is not None:
        tasks = tuple(replace(task, camera_rig=args.camera_rig) for task in tasks)
    selected_arm = ARAT_ARMS.arm(args.arm)
    if not args.view_only:
        _validate_arm_selection(selected_arm, tasks, args)
    if (
        not math.isfinite(args.assisted_grasp_mu)
        or args.assisted_grasp_mu <= 0
        or not math.isfinite(args.assisted_grasp_weight_factor)
        or args.assisted_grasp_weight_factor <= 0
        or not math.isfinite(args.assisted_grasp_force_floor)
        or args.assisted_grasp_force_floor < 0
        or not math.isfinite(args.assisted_grasp_squeeze_delta_rad)
        or args.assisted_grasp_squeeze_delta_rad < 0
    ):
        raise SystemExit(
            "--assisted-grasp-mu and --assisted-grasp-weight-factor must be positive; "
            "--assisted-grasp-force-floor and --assisted-grasp-squeeze-delta-rad non-negative"
        )
    if not 0.01 <= args.object_depenetration_velocity <= 100.0:
        raise SystemExit("--object-depenetration-velocity must be between 0.01 and 100 m/s")
    if not 0.03 <= args.assisted_grasp_window <= 2.0:
        raise SystemExit("--assisted-grasp-window must be between 0.03 and 2 seconds")
    if not args.assisted_grasp and args.assisted_grasp_window != 0.3:
        raise SystemExit("--assisted-grasp-window requires --assisted-grasp")
    if args.assisted_grasp_weld_stiffness <= 0 or args.assisted_grasp_weld_angular_stiffness <= 0:
        raise SystemExit(
            "--assisted-grasp-weld-stiffness and --assisted-grasp-weld-angular-stiffness must be positive"
        )
    if not args.assisted_grasp and (
        args.assisted_grasp_weld != "rigid"
        or args.assisted_grasp_weld_stiffness != 3000.0
        or args.assisted_grasp_weld_angular_stiffness != 20.0
    ):
        raise SystemExit("--assisted-grasp-weld and its parameters require --assisted-grasp")
    if not args.assisted_grasp and (
        args.assisted_grasp_criterion != "contact_opposition"
        or args.assisted_grasp_mu != 0.5
        or args.assisted_grasp_weight_factor != 2.0
        or args.assisted_grasp_force_floor != 0.5
        or args.assisted_grasp_squeeze_delta_rad != 0.03
    ):
        raise SystemExit("--assisted-grasp-criterion and its parameters require --assisted-grasp")
    if args.assisted_grasp and args.view_only:
        raise SystemExit(
            "--assisted-grasp is only supported during teleoperation, not with --view-only"
        )
    if args.assisted_grasp_debug and not args.assisted_grasp:
        raise SystemExit("--assisted-grasp-debug requires --assisted-grasp")
    if args.visualize_arm_markers and args.view_only:
        raise SystemExit(
            "--visualize-arm-markers is only supported during teleoperation, not with --view-only"
        )
    if args.recording_path is not None and args.view_only:
        raise SystemExit(
            "--recording-path is only supported during teleoperation, not with --view-only"
        )
    if args.engage_after is not None and args.view_only:
        raise SystemExit("--engage-after needs a tracking source; drop --view-only")
    if args.record_hand_poses and args.view_only:
        raise SystemExit(
            "--record-hand-poses is only supported during teleoperation, not with --view-only"
        )
    if (args.record_hand_source or args.record_wrist_source) and not (
        args.record_hand_poses or args.emg
    ):
        raise SystemExit(
            "Record-only tracking sources require --record-hand-poses or --emg"
        )
    if args.emg_bridge and (
        args.emg_device is not None or args.emg_adapter != "hci0" or args.emg_sdk_path is not None
        or args.emg_hpf is not None or args.emg_lpf is not None or args.emg_notch is not None or args.visualize_decoder
    ):
        raise SystemExit(
            "--emg-bridge takes the samples from the dexemg bridge: the band, SDK, filter and decoder-preview "
            "options of --emg do not apply (the bridge sets the filters; its window shows the decoder)"
        )
    if args.emg and args.view_only:
        raise SystemExit(
            "--emg is only supported during teleoperation, not with --view-only"
        )
    if args.emg and len(tasks) != 1:
        raise SystemExit(
            "--emg requires a single --task so one wristband stream maps to one recording"
        )
    if not args.emg and (
        args.emg_device is not None
        or args.emg_sdk_path is not None
        or args.no_emg_display
        or args.visualize_decoder
        or args.emg_hpf is not None
        or args.emg_lpf is not None
        or args.emg_notch is not None
        or args.emg2pose_root is not None
        or args.emg2pose_checkpoint is not None
    ):
        raise SystemExit("EMG device, SDK, display, and decoder options require --emg")
    if args.visualize_decoder and args.no_emg_display:
        raise SystemExit(
            "--visualize-decoder requires the EMG display; remove --no-emg-display"
        )
    if not args.visualize_decoder and (
        args.emg2pose_root is not None
        or args.emg2pose_checkpoint is not None
        or args.emg2pose_device is not None
        or args.emg2pose_inference_hz is not None
    ):
        raise SystemExit("emg2pose path and device options require --visualize-decoder")
    if args.emg2pose_inference_hz is not None and args.emg2pose_inference_hz <= 0:
        raise SystemExit("--emg2pose-inference-hz must be positive")
    if args.emg_scan_ms <= 0 or args.emg_connect_timeout <= 0:
        raise SystemExit("EMG scan and connection timeouts must be positive")
    if args.recording_path is not None and len(tasks) != 1:
        raise SystemExit(
            "--recording-path requires a single --task; record subscale activities to separate files"
        )
    _validate_manus_selection(args, tracking_selection)
    if not args.view_only and "dexemg" in tracking_selection.articulation_sources:
        from dex_teleop.tracking.dexemg import probe_dexemg_bridge

        print(probe_dexemg_bridge(args.dexemg_host, args.dexemg_port))
    if not args.view_only and args.emg_bridge:
        from dex_teleop.tracking.dexemg import probe_dexemg_bridge

        print(probe_dexemg_bridge(args.dexemg_host, args.dexemg_port, require_decoder=False))
    if not args.view_only and "vive_ultimate" in tracking_selection.wrist_sources:
        from dex_teleop.hand_bench.wrist_bench import vive_ultimate_preflight

        print(vive_ultimate_preflight(args.vive_ultimate_socket, args.vive_tracker_id))
    if (
        not args.view_only
        and "manus" in tracking_selection.wrist_sources
        and args.manus_core_calibration is None
    ):
        print(
            "MANUS Core-world calibration: built-in default (Core Y-up world rotated "
            "into the Z-up tracking frame, no wrist residual). Position and yaw are "
            "anchored at engagement; align SteamVR room-setup forward with the robot's "
            "+X or correct with --tracking-yaw-deg. Pass --manus-core-calibration for a "
            "surveyed robot frame."
        )
    data_root = Path(__file__).resolve().parents[4] / "datasets"
    configured_data_root = os.environ.get("OMNIGIBSON_DATA_PATH")
    if (
        configured_data_root is not None
        and Path(configured_data_root).expanduser().resolve() != data_root.resolve()
    ):
        raise SystemExit(
            "OMNIGIBSON_DATA_PATH points outside Behavior-1K-arat; unset it or set it to "
            f"{data_root}"
        )
    os.environ["OMNIGIBSON_DATA_PATH"] = str(data_root)
    # The Franka keeps the original call; another arm adds its own robot asset to the check.
    if selected_arm.stances is None:
        validate_runtime_assets(tasks)
    else:
        validate_runtime_assets(tasks, selected_arm)

    import omnigibson as og
    from omnigibson.macros import gm

    gm.ENABLE_OBJECT_STATES = True
    gm.USE_GPU_DYNAMICS = True
    gm.ENABLE_FLATCACHE = False
    gm.USE_PBR_MATERIALS = True
    # OmniGibson's temp folder (scene file + prebuilt USD, about 860 MB for an ARAT task) outlives a simulator
    # that is killed or crashes: remove the ones whose process is gone, and mark this run's.
    import omnigibson as _og_package
    from dex_teleop.omnigibson.tempdirs import mark_tempdir, remove_stale_tempdirs

    _removed, _freed = remove_stale_tempdirs()
    if _removed:
        print(f"Removed {_removed} temporary scene folder(s) left by earlier simulator runs ({_freed / 1e9:.1f} GB)")
    mark_tempdir(_og_package.tempdir)
    layout_name = "view_only" if args.view_only else "teleop"
    gm.GUI_VIEWPORT_ONLY = all(
        load_camera_rig(task.camera_rig)
        .layout(layout_name)
        .get("workspace", {})
        .get("viewport_only", False)
        for task in tasks
    )
    # View-only retains OmniGibson's viewer-camera viewport as the main window;
    # its active camera is selected by the YAML layout. Normal teleoperation
    # reuses Kit's main viewport without creating a viewer-camera render product.
    gm.RENDER_VIEWER_CAMERA = args.view_only
    logging.basicConfig(level=logging.INFO)

    enable_score = (
        not args.no_score and not args.view_only and not catalog.placeholder_goals
    )
    if not args.view_only and not args.no_score and catalog.placeholder_goals:
        LOGGER.warning(
            "ARAT scoring disabled: the task catalog still declares placeholder goals"
        )
    results_dir = make_results_dir(Path(args.results_dir)) if enable_score else None
    if results_dir is not None:
        print(f"ARAT results directory: {results_dir}")
    session = None
    if enable_score and args.subscale is not None:
        session = AratSessionScorer(
            {args.subscale.lower(): tuple(task.activity for task in tasks)}
        )

    worker = None
    emg_session = None
    shutdown = GracefulShutdown()
    launcher_error: BaseException | None = None
    try:
        if args.emg:
            recording_path = (
                Path(args.recording_path).expanduser()
                if args.recording_path
                else default_recording_path(tasks[0])
            )
            emg_session = EmgSession(
                emg_staging_path(recording_path),
                device=args.emg_device,
                adapter=args.emg_adapter,
                sdk_path=args.emg_sdk_path,
                scan_ms=args.emg_scan_ms,
                filter_hpf=True if args.emg_hpf is None else args.emg_hpf,
                filter_lpf=True if args.emg_lpf is None else args.emg_lpf,
                filter_notch=args.emg_notch or "both",
                visualize_decoder=args.visualize_decoder,
                emg2pose_root=args.emg2pose_root,
                emg2pose_checkpoint=args.emg2pose_checkpoint,
                decoder_device=args.emg2pose_device or "auto",
                decoder_hand=args.hand,
                decoder_inference_hz=args.emg2pose_inference_hz or 5.0,
                bridge_address=(args.dexemg_host, args.dexemg_port) if args.emg_bridge else None,
            )
            print(
                f"Starting EMG recording from the dexemg bridge at {args.dexemg_host}:{args.dexemg_port} "
                f"(staging: {emg_session.output_path.name})"
                if args.emg_bridge
                else f"Starting OYMotion EMG acquisition (staging: {emg_session.output_path.name})"
            )
            emg_session.start(timeout=args.emg_connect_timeout)
            print(
                f"EMG ready: {emg_session.metadata.get('device_name', 'OYMotion')} | "
                f"{emg_session.channel_count} ch @ {emg_session.sample_rate_hz:g} Hz"
            )
            print(
                f"EMG firmware filters: {emg_session.metadata.get('filter_configuration', 'unknown')}"
            )
            if args.visualize_decoder:
                print(
                    f"EMG2Pose target: {emg_session.metadata.get('decoder_inference_hz_target', 5.0):g} Hz | "
                    f"device: {emg_session.metadata.get('decoder_device', 'unknown')}"
                )
        if not args.view_only:
            factory = partial(
                _create_worker, args, tracking_selection, articulation_frame_transform
            )
            worker = (
                ProcessTrackingWorker(factory) if args.tracking_process else factory()
            )
            worker.start()
        ran_any = False
        for task in tasks:
            if session is not None and not session.should_administer(task.activity):
                print(f"Skipping {task.activity}: ARAT protocol short-circuit")
                continue
            if ran_any:
                og.clear()
            ran_any = True
            limit = args.steps if len(tasks) == 1 else args.steps_per_task
            if args.view_only:
                _run_viewer(task, limit, shutdown=shutdown)
            else:
                result = _run_task(
                    task,
                    worker,
                    args,
                    limit,
                    enable_score=enable_score,
                    placeholder_goals=catalog.placeholder_goals,
                    results_dir=results_dir,
                    shutdown=shutdown,
                    emg_session=emg_session,
                )
                if session is not None and result is not None:
                    session.record(task.activity, result.score)
            if shutdown.requested:
                break
        if session is not None:
            print(format_session_summary(session))
            session_path = write_session_result(session, results_dir)
            print(f"Wrote {session_path}")
    except KeyboardInterrupt:
        print(
            "\nStopping ARAT scene viewer"
            if args.view_only
            else "\nStopping ARAT teleoperation"
        )
    except BaseException as error:
        launcher_error = error
        if isinstance(error, Exception):
            print(
                "\nARAT launcher failed before shutdown:", file=sys.stderr, flush=True
            )
            traceback.print_exc()
            sys.stderr.flush()
        raise
    finally:
        cleanup_errors: list[tuple[str, BaseException]] = []
        for label, close in (
            ("tracking worker", None if worker is None else worker.close),
            ("EMG session", None if emg_session is None else emg_session.close),
            ("OmniGibson", lambda: _shutdown_omnigibson(og)),
        ):
            if close is None:
                continue
            try:
                close()
            except BaseException as error:
                cleanup_errors.append((label, error))
        cleanup_messages = [
            f"Could not close {label}: {error}" for label, error in cleanup_errors
        ]
        if launcher_error is not None:
            for message in cleanup_messages:
                launcher_error.add_note(message)
                LOGGER.error(message)
        elif cleanup_errors:
            failure = RuntimeError("ARAT launcher resources failed to close cleanly")
            for message in cleanup_messages:
                failure.add_note(message)
            raise failure from cleanup_errors[0][1]
