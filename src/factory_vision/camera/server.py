"""Local camera HTTP routes and inspection requests."""

import json
import re
import sqlite3
from base64 import b64encode
from decimal import DecimalException
from http.server import BaseHTTPRequestHandler
from importlib.resources import files
from time import perf_counter_ns
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from ..domain import Category
from ..exports import csv_text
from ..inspection import inspect
from ..results import FIELDS
from .belt_routes import BeltRoutes, BeltSettings
from .startup import run_station
from .threshold_routes import ThresholdRoutes


STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    **{f"/{name}.js": (f"{name}.js", "text/javascript; charset=utf-8")
       for name in ("i18n", "ui", "station-settings", "station-capture", "station-results", "station", "experiments")},
    "/station.css": ("station.css", "text/css; charset=utf-8"),
    "/experiments": ("experiments.html", "text/html; charset=utf-8"),
    "/experiments.css": ("experiments.css", "text/css; charset=utf-8"),
}


class CaptureHandler(BeltRoutes, ThresholdRoutes, BaseHTTPRequestHandler):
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
                return self._threshold_settings(self._inspection_model(parse_qs(urlsplit(self.path).query)))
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
            from .belt_routing import EXPORT_FIELDS, export_routes
            export_routes(self.server.output, rows)
            if self.path.endswith(".csv"):
                return self._send(200, "text/csv; charset=utf-8", csv_text((*FIELDS, *EXPORT_FIELDS), rows).encode("utf-8"), "inspections.csv")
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
        query = parse_qs(url.query)
        try:
            model = self._inspection_model(query)
        except ValueError as error:
            return self._json(400, {"error": str(error)})
        if url.path == "/api/thresholds":
            return self._save_threshold(model)
        if replay:
            return self._compare_belt_evidence(replay[1], model)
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
                if policy not in FRAME_POLICIES or (direction == STATIONARY and policy == "adaptive"):
                    raise ValueError("Geçersiz kare seçimi veya zemin ayarı.")
                glare = query.get("glare", ["1"])[0]
                if glare not in ("0", "1"):
                    raise ValueError("Geçersiz parlama ayarı.")
                glare_aware = glare == "1" and policy != "first" and category == Category.METAL_NUT
                strategy = query.get("strategy", ["M5"])[0]
                quota = query.get("quota", ["10"])[0]
                if strategy not in ("M4","M5") or quota not in ("0","5","10","20"):
                    raise ValueError("Geçersiz bant stratejisi veya REVIEW kotası.")
                belt_settings = BeltSettings(source, category, direction, reference, policy,
                                             foreground == "1", model, glare_aware,
                                             "M4" if direction == STATIONARY else strategy, int(quota))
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
            if source == "file":
                capture = self._inspect_photo(product_id, category, image, requested_ns, input_ns, model,
                                              foreground == "1")
            else:
                result = self._inspect(product_id, category, source, image, requested_ns, input_ns, model=model)
                capture = self._store_frame(image, category, source, result)
        except (OSError, sqlite3.Error) as error:
            return self._json(500, {"error": f"Could not save the capture: {error}"})
        return self._json(201, capture)

    def _inspect_photo(self, product_id, category, image, requested_ns, input_ns, model, reduce_background):
        from .live import locate_products
        from .photo import Photo, prepare_region

        regions = sorted(locate_products(image, category), key=lambda r: r.circle[:2])
        # A tightly framed bottle may have no separate silhouette. The category
        # guard still verifies the entire input before any anomaly scoring.
        if not regions and category == Category.BOTTLE and not reduce_background:
            result = self._inspect(product_id, category, "file", image, requested_ns, input_ns, model=model)
            return self._store_frame(image, category, "file", result)
        # Verify the same isolated product for every profile, even for a single upload.
        products = []
        acquisition_ns = input_ns - requested_ns
        if category == Category.HAZELNUT and getattr(model, "recover_shell", False):
            from .shell_camera import isolated_shell
            from .conveyor_tracking import isolated_analysis_box
            if not any(isolated_analysis_box(image, category, r, (o for o in regions if o is not r))
                       for r in regions):
                issue = "frame_not_isolated" if regions else "frame_no_product"
                single = isolated_shell(image, Photo(len(regions), issue=issue))
                if single.frame:
                    return self._inspect_region(product_id, category, image, requested_ns, input_ns,
                                                model, single, reduce_background)[0]
        for index, region in enumerate(regions or [None]):
            # A still photo has no conveyor queue. Give each crop its own processing turn.
            start = perf_counter_ns() if index else input_ns
            photo = (prepare_region(image, category, region, regions, start, acquisition_ns)
                     if region else Photo(0, issue="frame_no_product"))
            capture, result = self._inspect_region(
                uuid4().hex if index else product_id, category, image, start - acquisition_ns, start,
                model, photo, reduce_background)
            if not index:
                first = capture
            products.append(result)
        return {**first, "products": products} if len(products) > 1 else first

    def _inspect_region(self, product_id, category, image, requested_ns, input_ns, model, photo, reduce_background):
        circle, box, issue = photo.circle, photo.box, photo.issue
        crop, mask = (photo.frame.crop, photo.frame.mask) if photo.frame else (None, None)
        if category == Category.BOTTLE and photo.region_count == 0 and reduce_background:
            from .photo import fitted_bottle_mask
            from ..domain import UnscorableImage

            try:
                mask = fitted_bottle_mask(image)
                crop, issue = image, None
            except UnscorableImage as exc:
                issue = str(exc)
        result = self._inspect(product_id, category, "file", crop, requested_ns, input_ns, issue, model=model,
                               foreground=mask if reduce_background else None)
        if (category == Category.BOTTLE and getattr(model, "aligned_bottle", False) and photo.region_count == 1
                and result["error_detail"] in {"frame_not_isolated", "bottle_rim_not_visible"}):
            # A tight preliminary crop can cut through the rim. Retry the geometry on the uploaded frame.
            from PIL import Image

            # The aligned scorer derives its own circular mask from the fitted rim.
            full_mask = Image.new("L", image.size, 255) if reduce_background else None
            result = self._inspect(product_id, category, "file", image, requested_ns, input_ns, model=model,
                                   foreground=full_mask)
            box = None
        return self._store_frame(image, category, "file", result, circle, box), result

    def _read_json(self, name, limit, **options):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit or self.headers.get_content_type() != "application/json":
            raise ValueError(f"{name} isteği geçerli bir JSON nesnesi olmalı.")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError(f"{name} isteği eksik.")
        return json.loads(raw, **options)

    def _compare_experiment(self):
        try:
            request = self._read_json("Karşılaştırma", 1024)
            if not isinstance(request, dict) or not all(isinstance(request.get(key), str) for key in ("source", "scenario")):
                raise ValueError("Veri kaynağı ve senaryo seçilmeli.")
            report = self.server.experiments.compare(
                request["source"], request["scenario"], include_m5=request.get("include_m5") is True)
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
            if has_usable_detail(candidate):
                frame_status = "analyzed"
                circle = region.circle
                analysis_box = candidate_box
                result = self._inspect(product_id, category, source, candidate, requested_ns, input_ns, model=model)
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

    def _inspect(self, product_id, category, source, image, requested_ns, input_ns, error_detail=None, *, model,
                 foreground=None, simulated_processing_ns=None, timing=None, shell_frames=(), shell_log=None):
        override = None if model is None else self.server.inspections.threshold_overrides(model.identifier).get(category)
        if category == Category.HAZELNUT and hasattr(model, "for_shell"):
            views = [(f.frame, f.crop, f.mask if foreground is not None else None) for f in shell_frames]
            model = model.for_shell(views, override, shell_log)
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
    return run_station(CaptureHandler, argv)


if __name__ == "__main__":
    raise SystemExit(main())
