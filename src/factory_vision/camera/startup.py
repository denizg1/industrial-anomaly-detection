"""Serve the camera capture station on the local computer."""

import argparse
import sqlite3
from collections import OrderedDict, deque
from decimal import Decimal
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from ..domain import TimingParameters
from ..results import InspectionLog
from .experiments import ExperimentInputs
from .profile_thresholds import station_profiles


def _profile_info(pair):
    if pair is None:
        return None
    raw, filtered = pair
    return {
        "model_id": getattr(raw, "identifier", None),
        "filtered_model_id": getattr(filtered, "identifier", None),
        "foreground_scoring": hasattr(raw, "score_foreground"),
    }


def run_station(handler, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--camera-v2", type=int, choices=(224, 384),
                         help="experimental standalone multi-scale FV Camera resolution")
    parser.add_argument("--camera-v2-mode", choices=("joint", "joint_camera", "multi", "multi_camera"),
                        help="V2 comparison variant (default: multi_camera)")
    cameras.add_argument("--shell-camera", action="store_true",
                        help="experimental standalone FV Camera hazelnut scoring, higher defect escape risk")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=Path("results/captures"))
    parser.add_argument("--database", type=Path, help="SQLite log (default: inspections.sqlite3 next to the capture directory)")
    parser.add_argument("--model", type=Path,
                        help="local model artifact (default: latest installed camera calibration, then original PatchCore or baseline)")
    parser.add_argument("--no-download", action="store_true",
                        help="use local models or verified cached profiles only")
    parser.add_argument("--original-model", type=Path,
                        help="original MVTec PatchCore artifact (default: patchcore.npz next to the configured model)")
    parser.add_argument("--experiment-manifest", type=Path, default=Path("results/mvtec_ad_split.json"))
    parser.add_argument("--experiment-config", type=Path, default=Path("configs/conveyor_experiment.json"))
    parser.add_argument("--experiment-scores", type=Path, help="local score snapshot (default: Phase 6, then Phase 4)")
    parser.add_argument("--speed-m-s", type=float, default=1.0, help="simulated conveyor speed")
    parser.add_argument("--distance-m", type=float, default=0.25, help="simulated distance to the rejector")
    parser.add_argument("--actuator-ms", type=float, default=30.0)
    parser.add_argument("--safety-ms", type=float, default=10.0)
    parser.add_argument("--android-url", help="local Android HTTP URL")
    parser.add_argument("--industrial", action="store_true", help="enable the Basler area-scan adapter")
    parser.add_argument("--serial", default="", help="Basler camera serial when several cameras are present")
    parser.add_argument("--industrial-trigger", choices=("software", "hardware", "free-run"), default="software")
    parser.add_argument("--trigger-line", default="Line1", help="camera input for a hardware trigger")
    args = parser.parse_args(argv)
    if args.camera_v2_mode and not args.camera_v2:
        parser.error("--camera-v2-mode requires --camera-v2")
    try:
        from .captures import decode_frame, save_capture
        from .sources import MAX_FRAME_BYTES, AndroidCamera, CaptureError, IndustrialCamera
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        parser.error("Install the camera extra with python -m pip install '.[camera]'.")
    cameras = {}
    model = None
    original_model = None
    try:
        if args.android_url:
            cameras["android"] = AndroidCamera(args.android_url)
        if args.industrial:
            cameras["industrial"] = IndustrialCamera(args.serial, args.industrial_trigger, args.trigger_line)
        model_dir = Path("models")
        camera_models = (
            model_dir / "patchcore_camera_bottle_palette.npz",
            model_dir / "patchcore_camera_nut_reference.npz",
            model_dir / "patchcore_camera_lighting.npz",
            model_dir / "patchcore_camera_metal_nut_palette.npz",
            model_dir / "patchcore.npz",
        )
        model_path = args.model or next((path for path in camera_models if path.is_file()), model_dir / "baseline.npz")
        if args.model or model_path.exists():
            from ..vision.models import load_model

            model = load_model(model_path)
        original_path = args.original_model or model_path.with_name("patchcore.npz")
        if not args.original_model and not original_path.is_file():
            original_path = Path("models/patchcore.npz")
        if args.original_model or original_path.is_file():
            from ..vision.models import load_model
            from ..vision.patchcore_model import VERSION

            original_model = model if original_path.resolve() == model_path.resolve() else load_model(original_path)
            if not getattr(original_model, "identifier", "").startswith(f"{VERSION}-"):
                raise ValueError("The original MVTec model must use unmodified MVTec training images.")
        if model is None and original_model is None:
            from .station_models import released_models

            model, original_model = released_models(model_dir, offline=args.no_download)
        if getattr(model, "identifier", "").startswith("camera-bottle-palette-v1-"):
            from ..vision.hybrid import HybridModel

            model = HybridModel(model)
        profiles = station_profiles(model, original_model, shell_camera=args.shell_camera,
                                    camera_v2=args.camera_v2, v2_mode=args.camera_v2_mode or "multi_camera")
        simulation = TimingParameters(
            conveyor_speed_m_s=Decimal(str(args.speed_m_s)),
            distance_to_rejector_m=Decimal(str(args.distance_m)),
            processing_time_s=Decimal(0),
            actuator_time_s=Decimal(str(args.actuator_ms)) / 1000,
            safety_margin_s=Decimal(str(args.safety_ms)) / 1000,
        )
        inspections = InspectionLog(args.database or args.output.parent / "inspections.sqlite3")
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install the analysis extra, or the patchcore extra for a PatchCore model.")
    except (CaptureError, ValueError, OSError, OverflowError, sqlite3.Error, KeyError) as error:
        parser.error(str(error))
    with server:
        server.output = args.output
        server.cameras = cameras
        server.backgrounds = deque(maxlen=8)
        server.background_lock = Lock()
        server.belt_sessions = OrderedDict()
        server.belt_lock = Lock()
        server.inspections = inspections
        final_scores = Path("results/phase6_final/scores.json")
        experiment_scores = args.experiment_scores or (
            final_scores if final_scores.is_file() else Path("results/phase4_patchcore/scores.json")
        )
        server.experiments = ExperimentInputs(args.experiment_manifest, args.experiment_config, experiment_scores)
        server.profiles = profiles
        server.conveyor = simulation
        server.config = {
            "android": "android" in cameras,
            "industrial": "industrial" in cameras,
            "industrial_trigger": args.industrial_trigger,
            **_profile_info(profiles["configured"]),
            "aligned_bottle": getattr(model, "aligned_bottle", False),
            "hybrid": getattr(model, "hybrid", False),
            "fusion": _profile_info(profiles.get("fusion")),
            "unaligned_camera": _profile_info(profiles.get("configured_unaligned")),
            "original_mvtec": _profile_info(profiles.get("original_mvtec")),
            "stationary_tracking": True,
            "video_upload": True,
        }
        server.max_frame_bytes = MAX_FRAME_BYTES
        server.decode = decode_frame
        server.save = save_capture
        server.capture_error = CaptureError
        print(f"Capture station: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
