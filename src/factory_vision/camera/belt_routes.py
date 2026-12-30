"""Belt sessions, timed frame selection and recorded evidence."""

import json
import sqlite3
from base64 import b64encode
from dataclasses import asdict, replace
from decimal import Decimal, DecimalException
from threading import Timer
from time import perf_counter_ns
from typing import NamedTuple, Optional

from ..domain import Category


STATIONARY_BUDGET_S = Decimal("0.25")


class BeltSettings(NamedTuple):
    source: str
    category: Category
    direction: str
    reference: str
    policy: str
    foreground: bool
    model: object
    glare_aware: bool
    strategy: str = "M5"
    quota: int = 10


class CaptureBudget(NamedTuple):
    cutoff_ns: Optional[int]
    reserve_ns: int
    queued_products: int


class BeltRoutes:
    def _belt_frame(self, run, frame, settings, image, requested_ns, input_ns, background, video_time_ns):
        from .conveyor_tracking import REACQUIRE_NS, ConveyorTracker, isolated_analysis_box
        from .frame_selection import INITIAL_PROCESSING_NS, MIN_NEXT_FRAME_NS, candidate_frame, check_rim
        from .live import locate_products, preview_jpeg

        category, direction, policy = settings.category, settings.direction, settings.policy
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
            travel_ns = int(self.server.conveyor.available_time_s * 1_000_000_000)
            for track in tracks:
                if track.result is None:
                    track.observe(frame_ns, direction, image.size, travel_ns)
            visible = {track.product_id for track in tracks}
            pending = [track for track in tracker.tracks if track.result is None and track.observed_ns is not None and
                       (track.selection.best is not None or track.product_id in visible)]
            budget = self._capture_budget(pending, session) if policy != "first" else None
            finish_early = direction != "stationary" and budget is not None and budget.queued_products > 1
            for track in tracks:
                if track.observed_ns is None or track.result is not None or track.pending_record is not None:
                    continue
                if budget and track.selection.best is not None and frame_ns > track.selection.timer_deadline(budget.cutoff_ns)[0]:
                    continue
                region = track.region
                box = isolated_analysis_box(image, category, region, (other for other in regions if other is not region))
                issue = None
                if box is None:
                    box = region.analysis_box(image, category)
                    issue = "frame_not_isolated"
                if box:
                    check_start = perf_counter_ns()
                    acquisition_ns = input_ns - requested_ns if video_time_ns is None else 0
                    candidate = candidate_frame(image, region, box, frame, frame_ns, acquisition_ns,
                                                category=category, issue=issue, glare_aware=settings.glare_aware)
                    selection = track.selection
                    rim_check = (category == Category.BOTTLE and policy != "first"
                                 and getattr(settings.model, "aligned_bottle", False))
                    if rim_check and not candidate.issue:
                        candidate = check_rim(candidate)
                        selection.rim_checks.append(dict(frame=frame, radius=candidate.rim_radius,
                                                         contrast=candidate.rim_contrast, issue=candidate.issue))
                    if (category == Category.HAZELNUT and direction != "stationary" and policy != "first"
                            and not candidate.issue and hasattr(settings.model, "for_shell")
                            and not settings.model.balanced):
                        selection.shell_frames.append(candidate)
                    selection.offer(candidate, image, box, region.circle)
                    if rim_check:
                        selection.check_ns += perf_counter_ns() - check_start

            products, marks = [], []
            expired_ids = {track.product_id for track in expired}
            for track in sorted(pending, key=lambda item: item.priority):
                if track.result is None and track.selection.best is not None:
                    lost = (track.missing_since_ns is not None
                            and frame_ns - track.missing_since_ns > REACQUIRE_NS)
                    reason = "left_view" if track.product_id in expired_ids or lost else track.selection.reason(
                        policy, perf_counter_ns() if video_time_ns is None else frame_ns,
                        budget.cutoff_ns if budget else None, next_frame_ns,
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
                    if direction != "stationary":
                        product["strategy"] = settings.strategy
                products.append(product)
                marks.append((region.circle, track.product_id[:8]))
            payload = {"preview": b64encode(preview_jpeg(image, tracked=marks)).decode("ascii"),
                       "products": products, "new_ids": session["unreported_ids"]}
            session.update(frame=frame, response=payload)
            session["unreported_ids"] = []
            self._schedule_belt_timer(run, session)
        return self._json(200, payload)

    def _capture_budget(self, tracks, session):
        from .frame_selection import frame_collection_cutoff

        reserve_ns = session["reserve_ns"]
        if tracks and session["settings"].direction == "stationary":
            return CaptureBudget(None, reserve_ns, len(tracks))
        timing = self.server.conveyor
        overhead_ns = int((timing.actuator_time_s + timing.safety_margin_s) * 1_000_000_000)
        cutoff_ns = frame_collection_cutoff((track.deadline_ns - overhead_ns for track in tracks), 0, reserve_ns)
        return CaptureBudget(cutoff_ns, reserve_ns, len(tracks)) if cutoff_ns is not None else None

    def _schedule_belt_timer(self, run, session, retry_delay=0):
        previous = session.pop("timer", None)
        if previous:
            previous.cancel()
        settings = session["settings"]
        if settings.policy == "first" or settings.source == "video":
            return
        pending = [track for track in session["tracker"].tracks
                   if track.result is None and track.selection.best is not None]
        budget = self._capture_budget(pending, session)
        if budget is None:
            return
        deadlines = [
            (track.selection.timer_deadline(budget.cutoff_ns), track)
            for track in sorted(pending, key=lambda item: item.priority)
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
        settings = session["settings"]
        source, category, model = settings.source, settings.category, settings.model
        selection = track.selection
        first, selected = selection.first, selection.best
        if track.pending_record is None:
            aligned_bottle = category == Category.BOTTLE and getattr(model, "aligned_bottle", False)
            stationary = settings.direction == "stationary"
            timing = self.server.conveyor
            if stationary:
                timing = replace(timing, conveyor_speed_m_s=Decimal(1), distance_to_rejector_m=STATIONARY_BUDGET_S)
            video = source == "video"
            selection_ns = session["input_ns"] if video else processing_started_ns
            if video and budget and reason in ("deadline", "wait_limit", "left_view"):
                selection_ns = min(selection_ns, selection.timer_deadline(budget.cutoff_ns)[0])
            selection_ns = max(selected.captured_ns, selection_ns)
            selection_ms = (selection_ns - track.observed_ns) / 1_000_000
            turn_ns = selection_ns
            if video and not stationary:
                worker_ns = session.get("video_worker_available_ns", 0)
                turn_ns = max(selection_ns, worker_ns)
            if not stationary:
                remaining_s = Decimal(max(0, track.deadline_ns - turn_ns)) / 1_000_000_000
                timing = replace(timing, distance_to_rejector_m=remaining_s * timing.conveyor_speed_m_s)
            # Stationary replay retains its deterministic simulation. The moving
            # worker occupies only its measured scoring time, never upload time.
            simulated_ns = (0 if selected.issue else session["reserve_ns"]) if video and stationary else None
            # A live product's position clock already includes selection work.
            # Video timestamps contain only media time, so charge that work once.
            started = processing_started_ns - (selection.check_ns if video else 0)
            if simulated_ns is not None:
                simulated_ns += selection.check_ns

            shell_frames = [f for f in selection.shell_frames if f is not selected]
            shell_log = {}

            def inspect_frame(frame):
                return self._inspect(track.product_id, category, source, None if frame.issue else frame.crop,
                                     started - frame.acquisition_ns, started, frame.issue, model=model,
                                     foreground=frame.mask if settings.foreground else None,
                                     simulated_processing_ns=simulated_ns, timing=timing,
                                     shell_frames=shell_frames, shell_log=shell_log)

            result = inspect_frame(selected)
            retry = None
            if selection.alternate and result["score"] is None and result["error_detail"] in (
                    "bottle_rim_obscured", "bottle_rim_low_contrast", "bottle_rim_not_visible"):
                # Never retry a valid decision or a category mismatch. Keep the
                # original start time, including time spent on the failed try.
                reserve = session["reserve_ns"]
                free_ns = round((result["remaining_ms"] - result["required_ms"]) * 1_000_000)
                retry = dict(frame=selected.frame, issue=result["error_detail"], attempted=False)
                if free_ns >= reserve * (budget.queued_products if budget else 1):
                    retry["attempted"] = True
                    if simulated_ns is not None:
                        simulated_ns += reserve
                    selected, selection.image, selection.box, selection.circle = selection.alternate
                    selection.best = selected
                    result = inspect_frame(selected)
            overhead_ms = float((timing.actuator_time_s + timing.safety_margin_s) * 1000)
            service_ns = round((result["required_ms"] - overhead_ms) * 1_000_000)
            if video and not stationary:
                session["video_worker_available_ns"] = turn_ns + service_ns
            evidence = {
                "product_id": track.product_id, "policy": settings.policy, "selection_reason": reason,
                "inspection_mode": "stationary" if stationary else "belt",
                "candidate_count": selection.count, "foreground": settings.foreground,
                "foreground_mask_profile": "aligned_bottle" if aligned_bottle else {
                    Category.HAZELNUT: "hazelnut_shell",
                    Category.BOTTLE: "bottle_lip_if_visible",
                    Category.METAL_NUT: "edge_margin",
                }[category],
                "frame_issue": selected.issue or (result["error_detail"] if getattr(model, "hybrid", False) and result["score"] is None else None),
                "first": {"frame": first.frame, "quality": first.quality,
                          "offset_ms": (first.captured_ns - track.observed_ns) / 1_000_000},
                "selected": {"frame": selected.frame, "quality": selected.quality,
                             "offset_ms": (selected.captured_ns - track.observed_ns) / 1_000_000},
                "timing": {key: str(value) for key, value in asdict(timing).items()},
                "decision_budget_start": "processing_turn" if stationary else "position",
                "selection_ms": selection_ms,
                "remaining_at_selection_ms": (result["remaining_ms"] if stationary else
                                              max(0, track.deadline_ns - selection_ns) / 1_000_000),
                "processing_budget_used_ms": service_ns / 1_000_000,
                "remaining_after_reserve_ms": result["remaining_ms"] - result["required_ms"],
                **{key: result[key] for key in ("model_id", "score", "decision", "tau", "delta", "inference_ms")},
            }
            if shell_frames:
                evidence["shell_frames"] = [f.frame for f in shell_frames]
            if shell_log:
                evidence["shell_hole"] = shell_log
            if selection.rim_checks:
                evidence.update(rim_checks=selection.rim_checks, quality_check_ms=selection.check_ns / 1e6)
            if retry:
                evidence["rim_retry"] = retry
            # Capture the opposite setting too, so replay remains reproducible after edits.
            if model is not None and category in model.thresholds:
                pair = next(pair for pair in self.server.profiles.values() if model in pair)
                other = pair[int(not settings.foreground)]
                if other is not model:
                    alternate = self.server.inspections.threshold_overrides(other.identifier).get(
                        category, other.thresholds[category])
                    evidence["alternate_threshold"] = {
                        "tau": str(alternate.tau), "delta": str(alternate.delta),
                        "model_id": other.identifier,
                    }
            if not stationary:
                from .belt_routing import route_track
                routing = route_track(session, track, timing, turn_ns, service_ns, result)
                evidence.update(routing=routing, decision=result["decision"])
                first_turn = max(first.captured_ns, worker_ns) if video else first.captured_ns
                evidence["first_turn_s"] = str(Decimal(first_turn)/1_000_000_000)
                evidence.update(remaining_at_first_ms=max(0, track.deadline_ns - first_turn) / 1_000_000,
                                queue_ms=(turn_ns - selection_ns) / 1_000_000,
                                remaining_at_turn_ms=result["remaining_ms"])
            if video:
                evidence.update(timing_clock="video", simulated_processing_ms=service_ns / 1_000_000,
                                simulated_processing_reserve_ms=session["reserve_ns"] / 1_000_000)
            if settings.glare_aware:
                evidence["glare_aware"] = True
                for key, candidate in (("first", first), ("selected", selected)):
                    evidence[key].update(glare_fraction=candidate.glare_fraction,
                                         saturated_fraction=candidate.saturated_fraction)
            if budget is not None:
                limit_ns, _ = selection.timer_deadline(budget.cutoff_ns)
                evidence.update(
                    frame_budget_ms=max(0, limit_ns - track.observed_ns) / 1_000_000,
                    processing_reserve_per_product_ms=budget.reserve_ns / 1_000_000,
                    queued_products=budget.queued_products,
                )
            track.pending_record = (result, evidence)
        result, evidence = track.pending_record
        extra = (f for f in selection.shell_frames if f is not selected)
        self._store_frame(selection.image, category, source, result, selection.circle, selection.box,
                          evidence=(evidence, first, selected, *extra))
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
                    budget = self._capture_budget(pending, session) if session["settings"].policy != "first" else None
                    for track in sorted(pending, key=lambda item: item.priority):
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
