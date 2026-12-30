"""Bind each camera scorer to two immutable sets of operating thresholds."""

import hashlib
import json
from copy import copy
from decimal import Decimal
from functools import partial
from importlib.resources import files

from ..domain import Category, CategoryThreshold


def bind_profiles(model, calibration):
    """Share expensive model weights, never mutate scores or thresholds across requests."""
    if model is None:
        return None, None
    entry = calibration["models"].get(model.identifier)
    if entry is None:
        return model, model
    if getattr(model, "base", model).manifest_sha256 != calibration["manifest_sha256"]:
        raise ValueError("Incompatible camera calibration manifest")
    profiles = []
    for mode in ("raw", "filtered"):
        settings = entry[mode]
        variant = copy(model)
        fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
        variant.identifier = f"{model.identifier}-{mode}-{fingerprint}"
        variant.thresholds = {}
        for category in Category:
            values = settings[category.value]
            variant.thresholds[category] = CategoryThreshold(Decimal(values["tau"]), Decimal(values["delta"]))
        profiles.append(variant)
    return tuple(profiles)


def station_profiles(model, original, *, shell_camera=False, camera_v2=None, v2_mode="multi_camera"):
    calibration = json.loads(files(__package__).joinpath("camera_thresholds.json").read_text(encoding="utf-8"))

    def camera_pair(scorer):
        extractor = getattr(getattr(scorer, "base", scorer), "extractor", None)
        if extractor is not None and hasattr(extractor, "backbone"):
            from .category_guard import verify_category

            # Offline evaluation may reuse this model without station checks.
            scorer = copy(scorer)
            scorer.category_guard = partial(verify_category, extractor)
        return bind_profiles(scorer, calibration)

    profiles = {"configured": camera_pair(model)}
    if getattr(model, "aligned_bottle", False):
        profiles["configured_unaligned"] = camera_pair(model.base)
        if getattr(model, "hybrid", False):
            from ..vision.fusion import FusionModel

            profiles["fusion"] = tuple(
                FusionModel(hybrid, camera)
                for hybrid, camera in zip(profiles["configured"], profiles["configured_unaligned"])
            )
    if camera_v2 is not None:
        from .multiscale import load_pair

        if shell_camera or "configured_unaligned" not in profiles:
            raise ValueError("V2 requires the standalone calibrated camera profile")
        profiles["configured_unaligned"] = load_pair(profiles["configured_unaligned"], camera_v2, v2_mode)
    if shell_camera:
        from .shell_camera import camera_only

        prior = profiles.get("configured_unaligned")
        if not prior:
            raise ValueError("Shell camera requires the calibrated FV camera model.")
        upgraded = camera_only(prior)
        if upgraded is prior:
            raise ValueError("Missing or incompatible shell profile. Run factory_vision.camera.fit_shell.")
        profiles["configured_unaligned"] = upgraded
    if original is not None:
        profiles["original_mvtec"] = camera_pair(original)
    return profiles
