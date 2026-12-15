"""Serve the camera capture station on the local computer."""

import argparse
import json
import re
import sqlite3
from base64 import b64encode
from collections import OrderedDict, deque
from dataclasses import asdict, replace
from decimal import Decimal, DecimalException, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from math import isfinite
from pathlib import Path
from threading import Lock, Timer
from time import perf_counter_ns
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from ..domain import Category, CategoryThreshold, TimingParameters
from ..exports import csv_text
from ..inspection import inspect
from ..results import FIELDS, InspectionLog
from .experiments import ExperimentInputs


STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/i18n.js": ("i18n.js", "text/javascript; charset=utf-8"),
    "/station.js": ("station.js", "text/javascript; charset=utf-8"),
    "/station.css": ("station.css", "text/css; charset=utf-8"),
    "/experiments": ("experiments.html", "text/html; charset=utf-8"),
    "/experiments.css": ("experiments.css", "text/css; charset=utf-8"),
    "/experiments.js": ("experiments.js", "text/javascript; charset=utf-8"),
}

STATIONARY_BUDGET_S = Decimal("0.25")


def _threshold_number(value) -> Decimal:
    if type(value) not in (str, int, Decimal):
        raise ValueError("Eşik ve belirsizlik payı sayı olmalı.")
    try:
        parsed = Decimal(value.strip().replace(",", ".") if isinstance(value, str) else value)
    except InvalidOperation as error:
        raise ValueError("Eşik ve belirsizlik payı sayı olmalı.") from error
    if not parsed.is_finite() or parsed < 0 or not isfinite(float(parsed)) or (parsed and not float(parsed)):
        raise ValueError("Eşik ve belirsizlik payı sonlu, sıfır veya pozitif olmalı.")
    return parsed


class CaptureHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def _allowed_hosts(self):
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _send(self, status, content_type, body, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

    def _inspection_model(self, url):
        profile = parse_qs(url.query).get("model_profile", ["configured"])[0]
        if profile == "configured":
            return self.server.model
        if profile == "configured_unaligned" and getattr(self.server.model, "aligned_bottle", False):
            return self.server.model.base
        if profile == "original_mvtec" and self.server.original_model is not None:
            return self.server.original_model
        raise ValueError("Orijinal MVTec modeli kullanılamıyor." if profile == "original_mvtec"
                         else "Geçersiz inceleme modeli profili.")

    def do_GET(self):
        if self.headers.get("Host") not in self._allowed_hosts():
            return self._json(403, {"error": "Open the capture station on localhost."})
        page = urlsplit(self.path).path
        if page in STATIC:
            filename, content_type = STATIC[page]
            return self._send(200, content_type, files(__package__).joinpath(filename).read_bytes())
        if self.path == "/api/config":
            return self._json(200, self.server.config)
        if self.path == "/api/experiments":
            try:
                return self._json(200, self.server.experiments.catalog())
            except (OSError, ValueError, KeyError, TypeError, DecimalException):
                return self._json(500, {"error": "Yerel deney ayarları okunamadı."})
        if page == "/api/thresholds":
            try:
                return self._threshold_settings(self._inspection_model(urlsplit(self.path)))
            except ValueError as error:
                return self._json(400, {"error": str(error)})
        if self.path == "/api/results":
            try:
                return self._json(200, self.server.inspections.recent())
            except sqlite3.Error as error:
                return self._json(500, {"error": f"Could not read the inspection log: {error}"})
        if self.path in ("/api/results.csv", "/api/results.json"):
            try:
                rows = self.server.inspections.export_rows()
            except sqlite3.Error as error:
                return self._json(500, {"error": f"Could not export the inspection log: {error}"})
            if self.path.endswith(".csv"):
                return self._send(200, "text/csv; charset=utf-8", csv_text(FIELDS, rows).encode("utf-8"), "inspections.csv")
            payload = (json.dumps(rows, indent=2) + "\n").encode("utf-8")
            return self._send(200, "application/json; charset=utf-8", payload, "inspections.json")
        evidence = re.fullmatch(r"/api/captures/([a-f0-9]{32})/evidence(?:/(first|selected))?", self.path)
        if evidence:
            return self._belt_evidence(*evidence.groups())
        saved = re.fullmatch(r"/api/captures/([a-f0-9]{32})(?:\?(marked|analysis)=1)?", self.path)
        if saved:
            try:
                directory = self.server.output / saved[1]
                image = (directory / "frame.png").read_bytes()
            except OSError:
                return self._json(404, {"error": "Saved frame not found."})
            if saved[2]:
                from .live import preview_jpeg

                try:
                    metadata = json.loads((directory / "capture.json").read_text())
                    circle = metadata.get("circle")
                    analysis_box = metadata.get("analysis_box")
                    regions = metadata.get("anomaly_regions", ())
                    if saved[2] == "analysis" and (analysis_box or regions):
                        analyzed = self.server.decode(image)
                        if analysis_box:
                            analyzed = analyzed.crop(analysis_box)
                        return self._send(200, "image/jpeg", preview_jpeg(analyzed, anomaly_regions=regions))
                    if saved[2] == "marked" and (circle or regions):
                        marked = preview_jpeg(self.server.decode(image), circle, anomaly_regions=regions,
                                              analysis_box=analysis_box)
                        return self._send(200, "image/jpeg", marked)
                except (OSError, ValueError, self.server.capture_error):
                    pass
            return self._send(200, "image/png", image)
        if self.path not in ("/api/preview/android", "/api/preview/industrial"):
            return self._json(404, {"error": "Endpoint not found."})
        source = self.path.rsplit("/", 1)[-1]
        if source == "industrial" and self.server.config["industrial_trigger"] == "hardware":
            return self._json(409, {"error": "Hardware-triggered capture must be armed from the station."})
        try:
            from .live import preview_jpeg

            image = self.server.decode(self._camera_frame(source))
        except self.server.capture_error as error:
            return self._json(503, {"error": str(error)})
        return self._send(200, "image/jpeg", preview_jpeg(image))

    def do_POST(self):
        host = self.headers.get("Host")
        if host not in self._allowed_hosts() or self.headers.get("Origin") != f"http://{host}":
            return self._json(403, {"error": "Requests must come from the local station page."})
        url = urlsplit(self.path)
        if self.path == "/api/experiments":
            return self._compare_experiment()
        replay = re.fullmatch(r"/api/captures/([a-f0-9]{32})/evidence/compare", url.path)
        finish = re.fullmatch(r"/api/belt/([a-f0-9]{32})/finish", self.path)
        if finish:
            return self._finish_belt(finish[1])
        routes = {
            "/api/capture/iphone": "mac_camera",
            "/api/capture/android": "android",
            "/api/capture/industrial": "industrial",
            "/api/capture/file": "file",
            "/api/capture/video": "video",
        }
        source = routes.get(url.path)
        if source is None and url.path != "/api/thresholds" and replay is None:
            return self._json(404, {"error": "Endpoint not found."})
        try:
            model = self._inspection_model(url)
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        if url.path == "/api/thresholds":
            return self._save_threshold(model)
        if replay:
            return self._compare_belt_evidence(replay[1], model)
        query = parse_qs(url.query)
        live = query.get("live", [""])[0]
        hardware = source == "industrial" and self.server.config["industrial_trigger"] == "hardware"
        unsupported_live = live and (live not in ("new", "ongoing", "reference", "belt") or source == "file"
                                     or (live in ("reference", "belt") and hardware))
        if unsupported_live or (source == "video" and live != "belt"):
            return self._json(400, {"error": "Invalid live inspection mode."})
        reference = query.get("reference", [""])[0]
        background = None
        if live in ("new", "ongoing", "belt") and reference:
            with self.server.background_lock:
                background = next((frame for key, camera, frame in self.server.backgrounds
                                   if (key, camera) == (reference, source)), None)
            if background is None:
                return self._json(409, {"error": "Boş kadrajın referansı sona erdi. Lütfen yeniden kaydet."})
        video_time_ns = None
        try:
            category = Category(query.get("category", [""])[0])
            foreground = query.get("foreground", ["0"])[0]
            if live == "belt" or source == "file":
                if foreground not in ("0", "1"):
                    raise ValueError("Geçersiz kare seçimi veya zemin ayarı.")
                if foreground == "1" and not hasattr(model, "score_foreground"):
                    raise ValueError("Zemin etkisini azaltmak için bir PatchCore modeli yükle.")
            if live == "belt":
                from .conveyor_tracking import DIRECTIONS, STATIONARY
                from .frame_selection import FRAME_POLICIES

                run = query.get("run", [""])[0]
                direction = query.get("direction", [""])[0]
                frame = query.get("frame", [""])[0]
                if (not re.fullmatch(r"[a-f0-9]{32}", run) or direction not in (*DIRECTIONS, STATIONARY)
                        or not re.fullmatch(r"[0-9]{1,9}", frame)):
                    raise ValueError("Invalid belt session, direction or frame number.")
                policy = query.get("policy", ["first"])[0]
                if policy not in FRAME_POLICIES:
                    raise ValueError("Geçersiz kare seçimi veya zemin ayarı.")
                glare = query.get("glare", ["1"])[0]
                if glare not in ("0", "1"):
                    raise ValueError("Geçersiz parlama ayarı.")
                glare_aware = glare == "1" and policy != "first" and category == Category.METAL_NUT
                belt_settings = (source, category, direction, reference, policy, foreground == "1", model, glare_aware)
                frame = int(frame)
                if source == "video":
                    media_time = query.get("video_time_us", [str(frame * 1_000_000 // 30)])[0]
                    if not re.fullmatch(r"[0-9]{1,14}", media_time):
                        raise ValueError("Geçersiz video zaman damgası.")
                    video_time_ns = int(media_time) * 1000
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        requested_ns = perf_counter_ns()
        input_ns = None
        product_id = uuid4().hex
        try:
            if source in ("mac_camera", "file", "video"):
                length = int(self.headers.get("Content-Length", "0"))
                allowed = ("image/jpeg", "image/png") if source == "file" else ("image/jpeg",)
                if not 0 < length <= self.server.max_frame_bytes or self.headers.get_content_type() not in allowed:
                    raise ValueError("Expected one JPEG or PNG image within the upload size limit.")
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("Incomplete camera frame.")
            elif live and hardware and source in self.server.cameras:
                data = self.server.cameras[source].poll_trigger()
                if data is None:
                    return self._send(204, "application/json", b"")
            else:
                data = self._camera_frame(source)
            input_ns = perf_counter_ns()
            image = self.server.decode(data)
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        except self.server.capture_error as error:
            if live:
                return self._json(503, {"error": str(error)})
            try:
                self.server.inspections.add(self._inspect(
                    product_id, category, source, None, requested_ns,
                    input_ns if input_ns is not None else perf_counter_ns(), str(error), model=model,
                ))
            except sqlite3.Error as log_error:
                return self._json(500, {"error": f"Could not save the inspection log: {log_error}"})
            return self._json(503, {"error": str(error)})
        except OSError as error:
            return self._json(503, {"error": f"Could not read the image: {error}"})

        try:
            if live == "reference":
                from .live import sample_frame

                reference = uuid4().hex
                with self.server.background_lock:
                    self.server.backgrounds.append((reference, source, sample_frame(image)))
                return self._json(200, {"reference": reference})
            if live == "belt":
                return self._belt_frame(run, frame, belt_settings, image, requested_ns, input_ns,
                                        background, video_time_ns)
            if live:
                return self._live_frame(
                    product_id, category, source, image, requested_ns, input_ns,
                    save=hardware or live == "new", background=background, model=model,
                )
            aligned_bottle = category == Category.BOTTLE and getattr(model, "aligned_bottle", False)
            if source == "file" and (foreground == "1" or aligned_bottle):
                capture = self._inspect_masked_photo(product_id, category, image, requested_ns, input_ns, model)
            else:
                result = self._inspect(product_id, category, source, image, requested_ns, input_ns, model=model)
                capture = self._store_frame(image, category, source, result)
        except (OSError, sqlite3.Error) as error:
            return self._json(500, {"error": f"Could not save the capture: {error}"})
        return self._json(201, capture)

    def _inspect_masked_photo(self, product_id, category, image, requested_ns, input_ns, model):
        from .conveyor_tracking import isolated_analysis_box
        from .frame_selection import candidate_frame
        from .live import locate_products

        regions = locate_products(image, category)
        region = max(regions, key=lambda item: item.circle[2], default=None)
        circle, box, mask, crop = None, None, None, None
        issue = "frame_no_product"
        if region is not None:
            circle = region.circle
            box = isolated_analysis_box(image, category, region, (item for item in regions if item is not region))
            issue = "frame_not_isolated"
            if box is not None:
                candidate = candidate_frame(image, region, box, 0, input_ns, input_ns - requested_ns, category=category)
                issue = candidate.issue
                if not issue:
                    crop, mask = candidate.crop, candidate.mask
        result = self._inspect(product_id, category, "file", crop, requested_ns, input_ns, issue, model=model,
                               foreground=mask)
        if (category == Category.BOTTLE and getattr(model, "aligned_bottle", False) and len(regions) <= 1
                and result["error_detail"] in {"frame_no_product", "frame_not_isolated", "bottle_rim_not_visible"}):
            # A tight preliminary crop can cut through the rim. Retry the geometry on the uploaded frame.
            result = self._inspect(product_id, category, "file", image, requested_ns, input_ns, model=model)
            box = None
        return self._store_frame(image, category, "file", result, circle, box)

    def _belt_frame(self, run, frame, settings, image, requested_ns, input_ns, background, video_time_ns):
        from .conveyor_tracking import REACQUIRE_NS, ConveyorTracker, isolated_analysis_box
        from .frame_selection import INITIAL_PROCESSING_NS, MIN_NEXT_FRAME_NS, candidate_frame
        from .live import locate_products, preview_jpeg

        _, category, direction, _, policy, _, _, glare_aware = settings
        with self.server.belt_lock:
            session = self.server.belt_sessions.get(run)
            if session is None:
                if frame != 0:
                    return self._json(410, {"error": "Bant oturumu sona erdi. İncelemeyi yeniden başlat."})
                session = {"settings": settings, "tracker": ConveyorTracker(direction), "frame": -1,
                           "size": image.size, "reserve_ns": INITIAL_PROCESSING_NS, "unreported_ids": []}
                self.server.belt_sessions[run] = session
                if len(self.server.belt_sessions) > 8:
                    self.server.belt_sessions.popitem(last=False)
            if settings != session["settings"] or image.size != session["size"] or frame < session["frame"]:
                return self._json(400, {"error": "Bant oturumunun kamera ayarı veya kare sırası değişti."})
            self.server.belt_sessions.move_to_end(run)
            if frame == session["frame"]:
                if video_time_ns is not None and video_time_ns != session["input_ns"]:
                    return self._json(400, {"error": "Geçersiz video zaman damgası."})
                return self._json(200, session["response"])

            frame_ns = input_ns if video_time_ns is None else video_time_ns
            previous_ns = session.get("input_ns")
            if video_time_ns is not None and previous_ns is not None and frame_ns <= previous_ns:
                return self._json(400, {"error": "Video kareleri artan zaman sırasıyla gönderilmeli."})
            regions = locate_products(image, category, background)
            if category == Category.BOTTLE and direction == "stationary":
                regions = [region for region in regions
                           if 0 < region.box[0] and 0 < region.box[1]
                           and region.box[2] < image.width and region.box[3] < image.height]
            tracker = session["tracker"]
            tracks, expired = tracker.update(regions, frame_ns, image, background)
            if video_time_ns is None:
                next_frame_ns = max(MIN_NEXT_FRAME_NS, frame_ns - (previous_ns or frame_ns))
            else:
                next_frame_ns = 1_000_000_000 // 30 if previous_ns is None else frame_ns - previous_ns
            session["input_ns"] = frame_ns
            for track in tracks:
                if track.observed_ns is None:
                    track.observed_ns = frame_ns
            visible = {track.product_id for track in tracks}
            pending = [track for track in tracker.tracks if track.result is None and
                       (track.selection.best is not None or track.product_id in visible)]
            budget = self._capture_budget(pending, session) if policy != "first" else None
            finish_early = direction != "stationary" and budget is not None and budget[2] > 1
            for track in tracks:
                if track.result is not None or track.pending_record is not None:
                    continue
                if budget and track.selection.best is not None and frame_ns > track.selection.timer_deadline(budget[0])[0]:
                    continue
                region = track.region
                box = isolated_analysis_box(image, category, region, (other for other in regions if other is not region))
                issue = None
                if box is None:
                    box = region.analysis_box(image, category)
                    issue = "frame_not_isolated"
                if box:
                    acquisition_ns = input_ns - requested_ns if video_time_ns is None else 0
                    candidate = candidate_frame(image, region, box, frame, frame_ns, acquisition_ns,
                                                category=category, issue=issue, glare_aware=glare_aware)
                    track.selection.offer(candidate, image, box, region.circle)

            products, marks = [], []
            expired_ids = {track.product_id for track in expired}
            for track in sorted(pending, key=lambda item: item.observed_ns):
                if track.result is None and track.selection.best is not None:
                    lost = (track.missing_since_ns is not None
                            and frame_ns - track.missing_since_ns > REACQUIRE_NS)
                    reason = "left_view" if track.product_id in expired_ids or lost else track.selection.reason(
                        policy, perf_counter_ns() if video_time_ns is None else frame_ns,
                        budget[0] if budget else None, next_frame_ns,
                        visible=track.product_id in visible, finish_early=finish_early,
                    )
                    if reason or track.pending_record:
                        self._record_belt_track(session, track, reason, budget)
            for track in tracks:
                region = track.region
                product = {"product_id": track.product_id, "score": None, "decision": None,
                           "has_candidate": track.selection is not None and track.selection.count > 0}
                if track.result is not None:
                    product.update(score=track.result["score"], decision=track.result["decision"],
                                   error_detail=track.result["error_detail"])
                products.append(product)
                marks.append((region.circle, track.product_id[:8]))
            payload = {"preview": b64encode(preview_jpeg(image, tracked=marks)).decode("ascii"),
                       "products": products, "new_ids": session["unreported_ids"]}
            session.update(frame=frame, response=payload)
            session["unreported_ids"] = []
            self._schedule_belt_timer(run, session)
        return self._json(200, payload)

    def _belt_travel_ns(self):
        timing = self.server.conveyor
        return int((timing.available_time_s - timing.actuator_time_s - timing.safety_margin_s) * 1_000_000_000)

    def _capture_budget(self, tracks, session):
        from .frame_selection import frame_collection_cutoff

        reserve_ns = session["reserve_ns"]
        if tracks and session["settings"][2] == "stationary":
            return None, reserve_ns, len(tracks)
        cutoff_ns = frame_collection_cutoff((track.observed_ns for track in tracks), self._belt_travel_ns(), reserve_ns)
        return (cutoff_ns, reserve_ns, len(tracks)) if cutoff_ns is not None else None

    def _schedule_belt_timer(self, run, session, retry_delay=0):
        previous = session.pop("timer", None)
        if previous:
            previous.cancel()
        policy = session["settings"][4]
        if policy == "first" or session["settings"][0] == "video":
            return
        pending = [track for track in session["tracker"].tracks
                   if track.result is None and track.selection.best is not None]
        budget = self._capture_budget(pending, session)
        if budget is None:
            return
        deadlines = [
            (track.selection.timer_deadline(budget[0]), track)
            for track in sorted(pending, key=lambda item: item.observed_ns)
        ]

        def flush_due_tracks():
            with self.server.belt_lock:
                if self.server.belt_sessions.get(run) is not session or session.get("timer") is not timer:
                    return
                try:
                    for (deadline, reason), track in sorted(deadlines, key=lambda entry: entry[0][0]):
                        if deadline <= perf_counter_ns() and track.result is None:
                            self._record_belt_track(session, track, reason, budget)
                except (OSError, sqlite3.Error):
                    self._schedule_belt_timer(run, session, retry_delay=.25)
                else:
                    self._schedule_belt_timer(run, session)

        earliest = min(deadline for (deadline, _), _ in deadlines)
        delay = max(retry_delay, (earliest - perf_counter_ns()) / 1_000_000_000)
        timer = Timer(delay, flush_due_tracks)
        timer.daemon = True
        session["timer"] = timer
        timer.start()

    def _record_belt_track(self, session, track, reason, budget=None):
        processing_started_ns = perf_counter_ns()
        source, category, direction, _, policy, foreground, model, glare_aware = session["settings"]
        selection = track.selection
        first, selected = selection.first, selection.best
        if track.pending_record is None:
            aligned_bottle = category == Category.BOTTLE and getattr(model, "aligned_bottle", False)
            stationary = direction == "stationary"
            timing = self.server.conveyor
            if stationary:
                timing = replace(timing, conveyor_speed_m_s=Decimal(1), distance_to_rejector_m=STATIONARY_BUDGET_S)
            selection_ns = processing_started_ns
            measured_start_ns = processing_started_ns if stationary else track.observed_ns
            simulated_processing_ns = None
            if source == "video":
                selection_ns = session["input_ns"]
                if budget and reason in ("deadline", "wait_limit", "left_view"):
                    selection_ns = min(selection_ns, selection.timer_deadline(budget[0])[0])
                selection_ns = max(track.observed_ns, selection_ns)
                measured_start_ns = processing_started_ns
                if selected.issue:
                    simulated_processing_ns = 0 if stationary else selection_ns - track.observed_ns
                else:
                    available_ns = session.get("video_worker_available_ns", 0)
                    turn_ns = max(selection_ns, available_ns)
                    ready_ns = turn_ns + session["reserve_ns"]
                    session["video_worker_available_ns"] = ready_ns
                    simulated_processing_ns = ready_ns - (turn_ns if stationary else track.observed_ns)
            selection_ms = (selection_ns - track.observed_ns) / 1_000_000
            result = self._inspect(track.product_id, category, source, None if selected.issue else selected.crop,
                                   measured_start_ns - selected.acquisition_ns, measured_start_ns,
                                   selected.issue, model=model,
                                   foreground=selected.mask if foreground else None,
                                   simulated_processing_ns=simulated_processing_ns, timing=timing)
            evidence = {
                "product_id": track.product_id, "policy": policy, "selection_reason": reason,
                "inspection_mode": "stationary" if stationary else "belt",
                "candidate_count": selection.count, "foreground": foreground,
                "foreground_mask_profile": "aligned_bottle" if aligned_bottle else {
                    Category.HAZELNUT: "hazelnut_shell",
                    Category.BOTTLE: "bottle_lip_if_visible",
                    Category.METAL_NUT: "edge_margin",
                }[category],
                "frame_issue": selected.issue or (result["error_detail"] if aligned_bottle and result["score"] is None else None),
                "first": {"frame": first.frame, "quality": first.quality,
                          "offset_ms": (first.captured_ns - track.observed_ns) / 1_000_000},
                "selected": {"frame": selected.frame, "quality": selected.quality,
                             "offset_ms": (selected.captured_ns - track.observed_ns) / 1_000_000},
                "timing": {key: str(value) for key, value in asdict(timing).items()},
                "decision_budget_start": "processing_turn" if stationary else "first_detection",
                "selection_ms": selection_ms,
                "remaining_at_selection_ms": result["remaining_ms"] - (0 if stationary else selection_ms),
                "processing_budget_used_ms": result["required_ms"] - float((timing.actuator_time_s + timing.safety_margin_s) * 1000),
                "remaining_after_reserve_ms": result["remaining_ms"] - result["required_ms"],
                **{key: result[key] for key in ("model_id", "score", "decision", "tau", "delta", "inference_ms")},
            }
            if simulated_processing_ns is not None:
                evidence.update(timing_clock="video", simulated_processing_ms=simulated_processing_ns / 1_000_000,
                                simulated_processing_reserve_ms=session["reserve_ns"] / 1_000_000)
            if glare_aware:
                evidence["glare_aware"] = True
                for key, candidate in (("first", first), ("selected", selected)):
                    evidence[key].update(glare_fraction=candidate.glare_fraction,
                                         saturated_fraction=candidate.saturated_fraction)
            if budget is not None:
                cutoff_ns, reserve_ns, queued_products = budget
                limit_ns, _ = selection.timer_deadline(cutoff_ns)
                evidence.update(
                    frame_budget_ms=max(0, limit_ns - track.observed_ns) / 1_000_000,
                    processing_reserve_per_product_ms=reserve_ns / 1_000_000,
                    queued_products=queued_products,
                )
            track.pending_record = (result, evidence)
        result, evidence = track.pending_record
        self._store_frame(selection.image, category, source, result, selection.circle, selection.box,
                          evidence=(evidence, first, selected))
        if source != "video":
            session["reserve_ns"] = max(session["reserve_ns"], perf_counter_ns() - processing_started_ns)
        track.result = result
        track.selection = None
        track.pending_record = None
        session["unreported_ids"].append(track.product_id)

    def _finish_belt(self, run):
        try:
            with self.server.belt_lock:
                session = self.server.belt_sessions.get(run)
                new_ids = []
                if session is not None:
                    timer = session.pop("timer", None)
                    if timer:
                        timer.cancel()
                    pending = [track for track in session["tracker"].tracks
                               if track.result is None and track.selection.best is not None]
                    budget = self._capture_budget(pending, session) if session["settings"][4] != "first" else None
                    for track in sorted(pending, key=lambda item: item.observed_ns):
                        self._record_belt_track(session, track, "stopped", budget)
                    new_ids = session["unreported_ids"]
                    self.server.belt_sessions.pop(run, None)
            return self._json(200, {"new_ids": new_ids})
        except (OSError, sqlite3.Error) as error:
            return self._json(500, {"error": str(error)})

    def _belt_evidence(self, product_id, stage):
        directory = self.server.output / product_id
        try:
            evidence = (directory / "evidence.json").read_bytes()
            if stage is None:
                return self._send(200, "application/json; charset=utf-8", evidence)
            if stage == "first":
                return self._send(200, "image/png", (directory / "first.png").read_bytes())
            from .live import preview_jpeg

            metadata = json.loads((directory / "capture.json").read_text())
            crop = self.server.decode((directory / "frame.png").read_bytes()).crop(metadata["analysis_box"])
            return self._send(200, "image/jpeg", preview_jpeg(crop))
        except (OSError, ValueError, KeyError, self.server.capture_error):
            return self._json(404, {"error": "Bu kayıt için kare kanıtı bulunamadı."})

    def _compare_belt_evidence(self, product_id, model):
        from .belt_replay import compare_evidence

        directory = self.server.output / product_id
        try:
            evidence = json.loads((directory / "evidence.json").read_text())
            metadata = json.loads((directory / "capture.json").read_text())
            comparison = compare_evidence(directory, metadata, evidence, model)
        except FileNotFoundError:
            return self._json(404, {"error": "Bu kayıt için kare kanıtı bulunamadı."})
        except (ValueError, TypeError, KeyError, DecimalException) as error:
            return self._json(409, {"error": str(error)})
        except OSError as error:
            return self._json(500, {"error": str(error)})
        return self._json(200, {"comparison": comparison})

    def _compare_experiment(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError("Karşılaştırma isteği geçerli bir JSON nesnesi olmalı.")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Karşılaştırma isteği eksik.")
            request = json.loads(raw)
            if not isinstance(request, dict) or not all(isinstance(request.get(key), str) for key in ("source", "scenario")):
                raise ValueError("Veri kaynağı ve senaryo seçilmeli.")
            report = self.server.experiments.compare(request["source"], request["scenario"])
            summary = report["summary"]
            payload = {"report": report, "summary_csv": csv_text(summary[0].keys(), summary)}
            return self._send(200, "application/json; charset=utf-8",
                              json.dumps(payload, default=str, allow_nan=False).encode("utf-8"))
        except FileNotFoundError as error:
            return self._json(404, {"error": str(error)})
        except (ValueError, UnicodeError) as error:
            return self._json(400, {"error": str(error)})
        except (OSError, KeyError, TypeError, DecimalException):
            return self._json(500, {"error": "Yerel deney verileri okunamadı."})

    def _live_frame(self, product_id, category, source, image, requested_ns, input_ns, save, background, model):
        from .live import has_usable_detail, locate_product, preview_jpeg

        region = locate_product(image, category, background)
        circle = None
        analysis_box = None
        result = None
        frame_status = "no_product"
        if region:
            candidate_box = region.analysis_box(image, category)
            candidate = image.crop(candidate_box)
            model_id = model.identifier if model is not None else ""
            archive_profile = category == Category.METAL_NUT and model_id.startswith(
                ("cad_assembly-", "m14_side_preview-")
            )
            if has_usable_detail(candidate):
                frame_status = "analyzed"
                circle = region.circle
                analysis_box = None if archive_profile else candidate_box
                analyzed = image if archive_profile else candidate
                result = self._inspect(product_id, category, source, analyzed, requested_ns, input_ns, model=model)
                if save:
                    self._store_frame(image, category, source, result, circle, analysis_box)
            else:
                frame_status = "blurry"
        jpeg = b64encode(preview_jpeg(image, circle)).decode("ascii")
        return self._json(200, {"preview": jpeg, "result": result, "analysis_box": analysis_box, "frame_status": frame_status})

    def _store_frame(self, image, category, source, result, circle=None, analysis_box=None, *, evidence=None):
        directory = self.server.output / result["product_id"]
        if evidence is not None and (directory / "evidence.json").is_file():
            capture = json.loads((directory / "capture.json").read_text())
        else:
            capture = self.server.save(self.server.output, image, category, source, result["product_id"], circle,
                                       analysis_box, evidence=evidence, anomaly_regions=result["anomaly_regions"])
        result["image_path"] = capture["image_path"]
        self.server.inspections.add(result, idempotent=evidence is not None)
        return capture

    def _threshold_settings(self, model):
        if model is None:
            return self._json(200, {"model_id": None, "categories": {}})
        try:
            overrides = self.server.inspections.threshold_overrides(model.identifier)
        except sqlite3.Error:
            return self._json(500, {"error": "Eşik ayarları okunamadı."})
        categories = {}
        for category, default in model.thresholds.items():
            active = overrides.get(category, default)
            categories[category.value] = {
                "tau": str(active.tau),
                "delta": str(active.delta),
                "default_tau": str(default.tau),
                "default_delta": str(default.delta),
                "review_min": str(active.tau - active.delta),
                "review_max": str(active.tau + active.delta),
                "custom": category in overrides,
            }
        return self._json(200, {"model_id": model.identifier, "categories": categories})

    def _save_threshold(self, model):
        if model is None:
            return self._json(409, {"error": "Eşik ayarlamak için bir model yüklenmeli."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError("Eşik isteği geçerli bir JSON nesnesi olmalı.")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Eşik isteği eksik.")
            body = json.loads(raw, parse_float=Decimal)
            if not isinstance(body, dict):
                raise ValueError("Eşik isteği geçerli bir JSON nesnesi olmalı.")
            if body.get("model_id") != model.identifier:
                return self._json(409, {"error": "Etkin model değişti. Paneli yenileyip tekrar deneyin."})
            category = Category(body.get("category"))
            if category not in model.thresholds:
                raise ValueError("Seçilen kategori için eşik bulunamadı.")
            if body.get("reset") is True:
                self.server.inspections.reset_threshold(model.identifier, category)
            else:
                threshold = CategoryThreshold(_threshold_number(body.get("tau")), _threshold_number(body.get("delta")))
                self.server.inspections.set_threshold(model.identifier, category, threshold)
        except (ValueError, UnicodeError) as error:
            return self._json(400, {"error": str(error)})
        except sqlite3.Error:
            return self._json(500, {"error": "Eşik ayarları kaydedilemedi."})
        return self._threshold_settings(model)

    def _inspect(self, product_id, category, source, image, requested_ns, input_ns, error_detail=None, *, model,
                 foreground=None, simulated_processing_ns=None, timing=None):
        override = None if model is None else self.server.inspections.threshold_overrides(model.identifier).get(category)
        return inspect(
            product_id, category, source, image, input_ns,
            (input_ns - requested_ns) / 1_000_000,
            self.server.conveyor if timing is None else timing, model, error_detail,
            threshold_override=override, foreground=foreground,
            simulated_processing_ns=simulated_processing_ns,
        )

    def _camera_frame(self, source):
        camera = self.server.cameras.get(source)
        if camera is None:
            raise self.server.capture_error(f"The {source} camera is not configured.")
        return camera.capture()

    def log_message(self, format, *args):
        # A live preview polls repeatedly. The station displays capture errors.
        return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=Path("results/captures"))
    parser.add_argument("--database", type=Path, help="SQLite log (default: inspections.sqlite3 next to the capture directory)")
    parser.add_argument("--model", type=Path,
                        help="local model artifact (default: latest installed camera calibration, then original PatchCore or baseline)")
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
            from ..vision.patchcore import VERSION

            original_model = model if original_path.resolve() == model_path.resolve() else load_model(original_path)
            if not getattr(original_model, "identifier", "").startswith(f"{VERSION}-"):
                raise ValueError("The original MVTec model must use unmodified MVTec training images.")
        aligned_path = model_path.with_name("patchcore_camera_bottle_view.npz")
        if getattr(model, "identifier", "").startswith("camera-bottle-palette-v1-") and aligned_path.is_file():
            from ..vision.bottle_view import load_bottle_view

            model = load_bottle_view(model, aligned_path)
        simulation = TimingParameters(
            conveyor_speed_m_s=Decimal(str(args.speed_m_s)),
            distance_to_rejector_m=Decimal(str(args.distance_m)),
            processing_time_s=Decimal(0),
            actuator_time_s=Decimal(str(args.actuator_ms)) / 1000,
            safety_margin_s=Decimal(str(args.safety_ms)) / 1000,
        )
        inspections = InspectionLog(args.database or args.output.parent / "inspections.sqlite3")
        server = ThreadingHTTPServer(("127.0.0.1", args.port), CaptureHandler)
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
        server.model = model
        server.original_model = original_model
        server.conveyor = simulation
        server.config = {
            "android": "android" in cameras,
            "industrial": "industrial" in cameras,
            "industrial_trigger": args.industrial_trigger,
            "model_id": model.identifier if model is not None else None,
            "foreground_scoring": hasattr(model, "score_foreground"),
            "aligned_bottle": getattr(model, "aligned_bottle", False),
            "unaligned_camera": {
                "model_id": model.base.identifier,
                "foreground_scoring": hasattr(model.base, "score_foreground"),
            } if getattr(model, "aligned_bottle", False) else None,
            "original_mvtec": {
                "model_id": original_model.identifier,
                "foreground_scoring": hasattr(original_model, "score_foreground"),
            } if original_model is not None else None,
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


if __name__ == "__main__":
    raise SystemExit(main())
