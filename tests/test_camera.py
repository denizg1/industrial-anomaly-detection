import base64
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from types import ModuleType, SimpleNamespace
from urllib.parse import urlsplit
from unittest.mock import MagicMock, patch
from uuid import uuid4

try:
    from PIL import Image, ImageDraw, ImageFilter
except ModuleNotFoundError:
    Image = None


@unittest.skipIf(Image is None, "install the camera extra to test camera capture")
class CameraStationTests(unittest.TestCase):
    def test_station_scripts_have_static_routes(self):
        import re
        from importlib.resources import files
        from factory_vision.camera.server import STATIC

        assets = files("factory_vision.camera")
        for page in ("index.html", "experiments.html"):
            scripts = re.findall(r'<script[^>]+src="([^"]+)"', assets.joinpath(page).read_text())
            self.assertIn("/ui.js", scripts)
            self.assertLess(scripts.index("/ui.js"), len(scripts) - 1)
            for url in scripts:
                filename, content_type = STATIC[url]
                self.assertIn("javascript", content_type)
                self.assertTrue(assets.joinpath(filename).is_file())

    def test_photo_issues_do_not_produce_a_scoring_frame(self):
        from factory_vision.camera import photo
        from factory_vision.domain import Category

        region = SimpleNamespace(circle=(10, 10, 5))
        for regions, issue in [([], "frame_no_product"), ([region], "frame_not_isolated")]:
            with patch.object(photo, "locate_products", return_value=regions), \
                    patch.object(photo, "isolated_analysis_box", return_value=None):
                result = photo.prepare_photo(Image.new("RGB", (20, 20)), Category.BOTTLE)
                self.assertEqual(result.issue, issue)
                self.assertEqual(result.region_count, len(regions))
                self.assertIsNone(result.frame)

    @classmethod
    def setUpClass(cls):
        picture = BytesIO()
        Image.new("RGB", (24, 12), "blue").save(picture, "JPEG")
        cls.jpeg = picture.getvalue()

        class Phone(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/shot.jpg":
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(cls.jpeg)

            def log_message(self, format, *args):
                pass

        phone = ThreadingHTTPServer(("127.0.0.1", 0), Phone)
        cls.addClassCleanup(phone.server_close)
        thread = Thread(target=phone.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(phone.shutdown)
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name) / "frames"
        src = Path(__file__).resolve().parents[1] / "src"
        process = subprocess.Popen(
            [
                sys.executable, "-m", "factory_vision.camera.server",
                "--no-download", "--port", "0", "--output", str(cls.output),
                "--android-url", f"http://127.0.0.1:{phone.server_port}",
            ],
            cwd=temporary.name,
            env={**os.environ, "PYTHONPATH": str(src)},
            stdout=subprocess.PIPE, text=True,
        )
        cls.addClassCleanup(process.stdout.close)

        def stop():
            process.terminate()
            process.wait(timeout=10)

        cls.addClassCleanup(stop)
        cls.origin = process.stdout.readline().strip().removeprefix("Capture station: ")
        cls.port = urlsplit(cls.origin).port
        if not cls.port:
            raise RuntimeError("Camera station did not start.")

    def request(self, method, path, body=None, origin=None, content_type="image/jpeg"):
        headers = {"Origin": origin or self.origin}
        if body is not None:
            headers["Content-Type"] = content_type
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body, headers)
            with connection.getresponse() as result:
                return result.status, result.read()
        finally:
            connection.close()

    def assert_capture(self, body, source):
        capture = json.loads(body)
        self.assertEqual(capture["source"], source)
        self.assertEqual(capture["category"], "bottle")
        saved = self.output / capture["image_path"]
        self.assertEqual(json.loads(saved.with_name("capture.json").read_text()), capture)
        with Image.open(saved) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (24, 12))
        code, image_data = self.request("GET", f"/api/captures/{capture['product_id']}")
        self.assertEqual((code, image_data), (200, saved.read_bytes()))
        return capture["product_id"]

    def test_browser_camera_posts_a_valid_live_frame(self):
        code, body = self.request("POST", "/api/capture/iphone?category=bottle", self.jpeg)
        self.assertEqual(code, 201)
        product_id = self.assert_capture(body, "mac_camera")
        code, body = self.request("GET", "/api/results")
        self.assertEqual(code, 200)
        record = next(row for row in json.loads(body)["records"] if row["product_id"] == product_id)
        self.assertEqual((record["decision"], record["error_detail"]), ("REVIEW", "model_unavailable"))

    def test_unavailable_original_profile_is_never_silently_replaced(self):
        _, config = self.request("GET", "/api/config")
        self.assertIsNone(json.loads(config)["original_mvtec"])
        for method, path in (("GET", "/api/thresholds?model_profile=original_mvtec"),
                             ("POST", "/api/capture/iphone?category=bottle&model_profile=original_mvtec")):
            code, body = self.request(method, path, self.jpeg if method == "POST" else None)
            self.assertEqual(code, 400)
            self.assertIn("Orijinal MVTec", json.loads(body)["error"])

    def test_saved_anomaly_marks_are_aligned_in_full_frame_and_crop(self):
        from factory_vision.camera.captures import save_capture
        from factory_vision.domain import Category

        product_id = uuid4().hex
        frame = Image.new("RGB", (300, 160), "#303030")
        save_capture(self.output, frame, Category.HAZELNUT, "mac_camera", product_id,
                     analysis_box=(90, 30, 230, 130), anomaly_regions=[[35, 35], [90, 55]])

        def marks(reply, centers):
            code, data = reply
            self.assertEqual(code, 200)
            with Image.open(BytesIO(data)) as annotated:
                for index, (x, y) in enumerate(centers):
                    pixels = list(annotated.crop((x - 9, y - 9, x + 10, y + 10)).getdata())
                    self.assertTrue(any(r > 125 and r > b + 60 and (g < 100 if index == 0 else g > 120)
                                        for r, g, b in pixels))

        route = f"/api/captures/{product_id}"
        marks(self.request("GET", route + "?marked=1"), [(125, 65), (180, 85)])
        marks(self.request("GET", route + "?analysis=1"), [(35, 35), (90, 55)])
        _, data = self.request("GET", route)
        with Image.open(BytesIO(data)) as original:
            self.assertEqual(original.tobytes(), frame.tobytes())

    def test_both_pages_load_with_a_language_query(self):
        for path in ("/?lang=en", "/experiments?lang=en"):
            with self.subTest(path=path):
                code, page = self.request("GET", path)
                self.assertEqual(code, 200)
                self.assertIn(b'id="ui-language"', page)
                self.assertIn(b'src="/i18n.js"', page)
        code, script = self.request("GET", "/i18n.js")
        self.assertEqual(code, 200)
        self.assertIn(b"Deadline-aware selection", script)

    def test_station_serves_comparison_and_keeps_demo_measurements_empty(self):
        code, page = self.request("GET", "/experiments")
        self.assertEqual(code, 200)
        self.assertIn(b'id="run-comparison"', page)
        _, body = self.request("GET", "/api/experiments")
        self.assertEqual(set(json.loads(body)), {"demo"})
        request = json.dumps({"source": "demo", "scenario": "demo"}).encode()
        code, body = self.request("POST", "/api/experiments", request, content_type="application/json")
        self.assertEqual(code, 200)
        payload = json.loads(body)
        report = payload["report"]
        self.assertEqual((report["source"], report["metadata"]["model_id"]), ("demo", None))
        self.assertEqual(set(report["routing"]), {"M1", "M2", "M3", "M4"})
        for row in report["products"]:
            self.assertIsNone(row["measured_inference_ms"])
            self.assertIsNone(row["measured_decision_ms"])
        rows = list(csv.DictReader(StringIO(payload["summary_csv"])))
        self.assertEqual(sum(row["category"] == "all" for row in rows), 4)
        self.assertTrue(all(not row["mean_inference_ms"] for row in rows))

    def test_experiment_requests_require_local_origin_and_valid_options(self):
        request = json.dumps({"source": "demo", "scenario": "../demo"}).encode()
        options = {"content_type": "application/json"}
        self.assertEqual(self.request("POST", "/api/experiments", request, origin="http://example.com", **options)[0], 403)
        self.assertEqual(self.request("POST", "/api/experiments", request, **options)[0], 400)
        self.assertEqual(self.request("POST", "/api/experiments", b'{"source":"mvtec","scenario":"nominal"}', **options)[0], 404)
        self.assertEqual(self.request("POST", "/api/experiments", b"{}", **options)[0], 400)

    def test_a_file_upload_is_inspected_and_recorded(self):
        code, body = self.request("POST", "/api/capture/file?category=bottle", self.jpeg)
        self.assertEqual(code, 201)
        product_id = self.assert_capture(body, "file")
        _, body = self.request("GET", "/api/results")
        self.assertIn(product_id, {row["product_id"] for row in json.loads(body)["records"]})

    def test_live_inspection_marks_the_product_and_only_logs_new_arrivals(self):
        def live_frame(image, mode):
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            code, body = self.request("POST", f"/api/capture/iphone?category=bottle&live={mode}", jpeg.getvalue())
            self.assertEqual(code, 200)
            return json.loads(body)

        empty = Image.new("RGB", (320, 200), "#eeeeee")
        product = empty.copy()
        ImageDraw.Draw(product).ellipse((185, 50, 265, 130), fill="#343434")
        self.assertIsNone(live_frame(empty, "new")["result"])
        first = live_frame(product, "new")
        self.assertIsNotNone(first["result"]["image_path"])
        self.assertIsNone(live_frame(product, "ongoing")["result"]["image_path"])
        self.assertIsNone(live_frame(empty, "ongoing")["result"])
        next_product = live_frame(product, "new")
        self.assertIsNotNone(next_product["result"]["image_path"])
        self.assertNotEqual(first["result"]["product_id"], next_product["result"]["product_id"])
        with Image.open(BytesIO(base64.b64decode(first["preview"]))) as preview:
            self.assertTrue(any(r > 175 and g < 85 and b < 85 for r, g, b in preview.crop((175, 40, 275, 140)).getdata()))
        with Image.open(self.output / first["result"]["image_path"]) as saved:
            self.assertFalse(any(r > 175 and g < 85 and b < 85 for r, g, b in saved.getdata()))
        code, marked = self.request("GET", f"/api/captures/{first['result']['product_id']}?marked=1")
        self.assertEqual(code, 200)
        with Image.open(BytesIO(marked)) as preview:
            self.assertTrue(any(r > 175 and g < 85 and b < 85 for r, g, b in preview.getdata()))
        code, analyzed = self.request("GET", f"/api/captures/{first['result']['product_id']}?analysis=1")
        self.assertEqual(code, 200)
        left, top, right, bottom = first["analysis_box"]
        with Image.open(BytesIO(analyzed)) as crop:
            self.assertEqual(crop.size, (right - left, bottom - top))
            self.assertLess(crop.width, 200)

    def test_bottle_rings_are_one_product_and_closeup_without_background_is_ignored(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        empty = Image.new("RGB", (320, 240), "#eeeeee")
        image = empty.copy()
        draw = ImageDraw.Draw(image)
        draw.ellipse((74, 37, 246, 209), outline="#232323", width=12)
        draw.ellipse((108, 71, 212, 175), outline="#606060", width=12)
        draw.ellipse((142, 105, 178, 141), fill="#606060")
        reference = sample_frame(empty)
        for background in (None, reference):
            with self.subTest(background=background is not None):
                regions = locate_products(image, Category.BOTTLE, background)
                self.assertEqual(len(regions), 1)
                self.assertAlmostEqual(regions[0].circle[0], 160, delta=3)
                self.assertGreater(regions[0].box[2] - regions[0].box[0], 160)

        closeup = Image.new("RGB", empty.size, "#68625b")
        surface = ImageDraw.Draw(closeup)
        surface.rectangle((0, 0, 320, 117), fill="#a6a39b")
        surface.ellipse((116, 57, 220, 161), fill="#222222")
        self.assertEqual(locate_products(closeup, Category.BOTTLE), [])
        self.assertEqual(locate_products(closeup, Category.BOTTLE, reference), [])

    def test_bottle_finds_the_outer_rim_when_clear_glass_has_low_contrast(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        background = Image.new("RGB", (640, 480), (232, 232, 230))
        image = background.copy()
        draw = ImageDraw.Draw(image)
        draw.ellipse((207, 128, 433, 354), outline="#d6d6d6", width=8)
        draw.ellipse((245, 166, 395, 316), outline="#d8d8d8", width=6)
        image = image.filter(ImageFilter.GaussianBlur(1.25))
        for reference in (None, sample_frame(background)):
            with self.subTest(reference=reference is not None):
                regions = locate_products(image, Category.BOTTLE, reference)
                self.assertEqual(len(regions), 1)
                self.assertAlmostEqual(regions[0].circle[0], 320, delta=4)
                self.assertGreater(regions[0].box[2] - regions[0].box[0], 210)

    def test_bottle_finds_low_contrast_glass_on_dark_and_colored_surfaces(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        for floor, rim in (((31, 36, 42), (47, 52, 58)), ((92, 62, 44), (108, 77, 58))):
            empty = Image.new("RGB", (480, 360), floor)
            image = empty.copy()
            ImageDraw.Draw(image).ellipse((142, 82, 338, 278), outline=rim, width=9)
            for reference in (None, sample_frame(empty)):
                self.assertEqual(locate_products(empty, Category.BOTTLE, reference), [])
                regions = locate_products(image, Category.BOTTLE, reference)
                self.assertEqual(len(regions), 1)
                self.assertAlmostEqual(regions[0].circle[0], 240, delta=4)
                self.assertGreater(regions[0].box[2] - regions[0].box[0], 185)

    def test_stationary_bottle_tracks_once_on_white_paper_with_dark_table_edges(self):
        empty = Image.new("RGB", (640, 480), "#232225")
        draw = ImageDraw.Draw(empty)
        for y in range(empty.height):
            tone = 207 + y // 17
            draw.line((46, y, 592, y), fill=(tone + 3, tone, tone - 4))
        product = empty.copy()
        draw = ImageDraw.Draw(product)
        draw.ellipse((214, 112, 430, 328), outline=(159, 155, 146), width=6)
        draw.ellipse((259, 151, 388, 280), outline=(112, 125, 106), width=12)
        run = uuid4().hex

        def send(frame, image):
            jpeg = BytesIO()
            image.filter(ImageFilter.GaussianBlur(1.5)).save(jpeg, "JPEG")
            query = f"category=bottle&live=belt&direction=stationary&run={run}&frame={frame}"
            status, body = self.request("POST", f"/api/capture/iphone?{query}", jpeg.getvalue())
            self.assertEqual(status, 200, body)
            return json.loads(body)

        self.assertEqual(send(0, empty)["products"], [])
        first = send(1, product)
        self.assertEqual(len(first["new_ids"]), 1)
        later = send(2, product)
        self.assertEqual([p["product_id"] for p in later["products"]], first["new_ids"])
        self.assertEqual(later["new_ids"], [])

    def test_stationary_tracker_waits_for_vacancy_before_assigning_a_new_id(self):
        from factory_vision.camera.conveyor_tracking import ConveyorTracker, REACQUIRE_NS
        from factory_vision.camera.live import locate_products
        from factory_vision.domain import Category

        for category in Category:
            with self.subTest(category=category):
                empty = Image.new("RGB", (320, 240), "#dedede")
                occupied = empty.copy()
                draw = ImageDraw.Draw(occupied)
                if category == Category.METAL_NUT:
                    draw.polygon([(98, 110), (107, 84), (123, 75), (155, 77), (174, 65),
                                  (198, 82), (212, 111), (201, 136), (175, 155),
                                  (145, 151), (119, 161), (100, 143)], fill="#899daa")
                    draw.ellipse((135, 94, 173, 135), fill="#151515")
                else:
                    color = "#ae6922" if category == Category.HAZELNUT else "#252525"
                    draw.ellipse((109, 65, 210, 164), fill=color)
                regions = locate_products(occupied, category)
                self.assertEqual(len(regions), 1)
                tracker = ConveyorTracker("stationary")
                tracks, _ = tracker.update(regions, 0, occupied)
                original_id = tracks[0].product_id
                blurred = occupied.filter(ImageFilter.GaussianBlur(12))
                tracker.update([], 1, blurred)
                tracker.update([], REACQUIRE_NS + 2, blurred)
                tracks, _ = tracker.update(regions, REACQUIRE_NS + 3, occupied)
                self.assertEqual([t.product_id for t in tracks], [original_id])
                tracker.update([], REACQUIRE_NS + 4, empty)
                tracks, _ = tracker.update(regions, 2 * REACQUIRE_NS + 5, occupied)
                self.assertNotEqual(tracks[0].product_id, original_id)

    def test_bottle_lip_mask_retains_the_complete_ring_and_the_interior(self):
        from factory_vision.camera.frame_selection import bottle_lip_mask

        image = Image.new("RGB", (200, 200), "#b2b2b2")
        draw = ImageDraw.Draw(image)
        draw.ellipse((37, 37, 163, 163), outline="#424b41", width=13)
        full_mask = Image.new("L", image.size, 255)
        refined = bottle_lip_mask(image, full_mask, (100, 100))
        self.assertEqual(refined.getpixel((100, 100)), 255)
        self.assertEqual(refined.getpixel((40, 100)), 255)
        self.assertEqual(refined.getpixel((10, 100)), 0)

    def test_moving_belt_tracks_two_products_and_records_each_only_once(self):
        run = uuid4().hex

        def send(frame, *centers):
            image = Image.new("RGB", (400, 240), "#eeeeee")
            draw = ImageDraw.Draw(image)
            for x in centers:
                draw.ellipse((x - 23, 94, x + 23, 146), fill="#303030")
                draw.ellipse((x - 12, 105, x + 12, 135), outline="#cccccc", width=4)
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            query = f"category=bottle&live=belt&direction=right&run={run}&frame={frame}"
            code, body = self.request("POST", f"/api/capture/iphone?{query}", jpeg.getvalue())
            self.assertEqual(code, 200, body)
            return json.loads(body)

        first = send(0, 50, 155)
        ids = set(first["new_ids"])
        self.assertEqual(len(ids), 2)
        self.assertEqual(first, send(0, 50, 155))
        moved = send(1, 84, 187)
        self.assertEqual({p["product_id"] for p in moved["products"]}, ids)
        self.assertEqual(moved["new_ids"], [])
        send(2)  # One missed frame does not reset product identity.
        returned = send(3, 150, 251)
        self.assertEqual({p["product_id"] for p in returned["products"]}, ids)
        self.assertEqual(returned["new_ids"], [])
        arrival = send(4, 52, 184, 285)
        self.assertEqual(len(arrival["new_ids"]), 1)
        self.assertTrue(ids.isdisjoint(arrival["new_ids"]))
        ids.update(arrival["new_ids"])
        _, body = self.request("GET", "/api/results")
        records = [row for row in json.loads(body)["records"] if row["product_id"] in ids]
        self.assertEqual(len(records), 3)
        self.assertTrue(all((self.output / row["image_path"]).is_file() for row in records))

    def test_uploaded_video_samples_share_product_identity_and_record_video_source(self):
        run = uuid4().hex
        ids = set()
        for index, x in enumerate((90, 99, 108)):
            image = Image.new("RGB", (320, 200), "#eeeeee")
            draw = ImageDraw.Draw(image)
            draw.ellipse((x - 25, 65, x + 25, 119), fill="#303030")
            draw.ellipse((x - 12, 76, x + 12, 108), outline="#cccccc", width=4)
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            query = f"category=bottle&live=belt&direction=right&run={run}&frame={index}"
            code, body = self.request("POST", f"/api/capture/video?{query}", jpeg.getvalue())
            self.assertEqual(code, 200, body)
            ids.update(json.loads(body)["new_ids"])
        self.assertEqual(len(ids), 1)
        code, body = self.request("POST", f"/api/belt/{run}/finish")
        self.assertEqual((code, json.loads(body)["new_ids"]), (200, []))
        _, body = self.request("GET", "/api/results")
        self.assertEqual([row["source"] for row in json.loads(body)["records"] if row["product_id"] in ids], ["video"])

    def test_belt_strategy_is_fixed_per_run_and_exported(self):
        image = Image.new("RGB", (320, 200), "#eeeeee")
        draw = ImageDraw.Draw(image)
        draw.ellipse((65, 65, 115, 119), fill="#303030")
        draw.ellipse((78, 76, 102, 108), outline="#cccccc", width=4)
        jpeg = BytesIO()
        image.save(jpeg, "JPEG")
        run = uuid4().hex
        base = f"/api/capture/video?category=bottle&live=belt&direction=right&run={run}"
        def send(opts):
            return self.request("POST", base + opts, jpeg.getvalue())
        self.assertEqual(send("&frame=0&strategy=M6")[0], 400)
        self.assertEqual(send("&frame=0&quota=150")[0], 400)
        opts = "&frame=0&strategy=M4&quota=20"
        code, data = send(opts)
        self.assertEqual(code, 200)
        pid, = json.loads(data)["new_ids"]
        self.assertEqual(json.loads(send(opts)[1])["new_ids"], [pid])
        self.assertEqual(send("&frame=1&strategy=M5&quota=20")[0], 400)
        self.assertEqual(send("&frame=1&strategy=M4&quota=10")[0], 400)
        self.request("POST", f"/api/belt/{run}/finish")
        rows = json.loads(self.request("GET", "/api/results.json")[1])
        matches = [r for r in rows if r["product_id"] == pid]
        self.assertEqual(len(matches), 1)
        self.assertEqual((matches[0]["strategy"], matches[0]["capacity"]), ("M4", 2))

    def test_video_frame_selection_uses_media_time_instead_of_upload_delay(self):
        empty = Image.new("RGB", (320, 240), "white")
        first = empty.copy()
        ImageDraw.Draw(first).ellipse((100, 72, 170, 144), fill="#303030")
        clean = first.copy()
        ImageDraw.Draw(clean).ellipse((114, 86, 156, 130), outline="#b0b0b0", width=3)
        first = first.filter(ImageFilter.GaussianBlur(2))

        def send(run, frame, time_us, image):
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            query = f"category=bottle&live=belt&direction=stationary&run={run}&frame={frame}&policy=fixed"
            code, body = self.request("POST", f"/api/capture/video?{query}&video_time_us={time_us}", jpeg.getvalue())
            self.assertEqual(code, 200, body)
            return json.loads(body)

        outcomes = []
        for delay in (0, .2):
            run = uuid4().hex
            started = send(run, 0, 0, first)
            product_id = started["products"][0]["product_id"]
            sleep(delay)
            send(run, 1, 33_333, clean)
            self.request("POST", f"/api/belt/{run}/finish")
            code, body = self.request("GET", f"/api/captures/{product_id}/evidence")
            self.assertEqual(code, 200, body)
            record = json.loads(body)
            self.assertEqual(record["timing_clock"], "video")
            self.assertEqual(record["selected"]["frame"], 1)
            outcomes.append(tuple(record[key] for key in ("selection_ms", "simulated_processing_ms", "decision")))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_two_products_get_separate_stationary_budgets_and_an_early_moving_cutoff(self):
        frame = Image.new("RGB", (400, 240), "#242525")
        draw = ImageDraw.Draw(frame)
        for x in (95, 270):
            draw.ellipse((x - 28, 90, x + 28, 146), fill="#ae6922")
            draw.ellipse((x - 15, 101, x + 15, 135), outline="#edac5f", width=5)
        jpeg = BytesIO()
        frame.save(jpeg, "JPEG")

        def send(run, direction, index, media_time):
            query = (f"category=hazelnut&live=belt&direction={direction}&run={run}&frame={index}"
                     f"&policy=fixed&video_time_us={media_time}")
            status, body = self.request("POST", f"/api/capture/video?{query}", jpeg.getvalue())
            self.assertEqual(status, 200, body)
            return json.loads(body)

        def records(ids):
            self.assertEqual(len(ids), 2)
            return [json.loads(self.request("GET", f"/api/captures/{product_id}/evidence")[1])
                    for product_id in ids]

        stationary = uuid4().hex
        self.assertEqual(send(stationary, "stationary", 0, 0)["new_ids"], [])
        self.assertEqual(send(stationary, "stationary", 1, 33_333)["new_ids"], [])
        for item in records(send(stationary, "stationary", 2, 300_000)["new_ids"]):
            self.assertNotIn("routing", item)
            self.assertEqual(item["decision_budget_start"], "processing_turn")
            self.assertEqual(item["remaining_at_selection_ms"], 250)
            self.assertEqual(item["simulated_processing_ms"], 80)
            self.assertEqual(item["selection_ms"], 240)

        moving = uuid4().hex
        # The downstream product already has less than one reserved slot left.
        # Inspect immediately, prioritizing it over the one near the entrance.
        first, second = records(send(moving, "right", 0, 0)["new_ids"])
        self.assertEqual(send(moving, "right", 1, 33_333)["new_ids"], [])
        self.assertLess(first["remaining_at_turn_ms"], second["remaining_at_turn_ms"])
        self.assertEqual(first["queue_ms"], 0)
        self.assertAlmostEqual(second["queue_ms"], first["processing_budget_used_ms"])
        for item in (first, second):
            self.assertEqual(item["routing"]["strategy"], "M5")
            self.assertEqual(item["decision_budget_start"], "position")
            self.assertEqual(item["frame_budget_ms"], 0)
            self.assertEqual(item["selection_ms"], 0)
            self.assertAlmostEqual(item["remaining_at_turn_ms"] + item["queue_ms"],
                                   item["remaining_at_selection_ms"])

    def test_belt_deadline_follows_each_direction_without_restarting(self):
        from factory_vision.camera.conveyor_tracking import Track

        for direction in ("right", "left", "up", "down"):
            track = Track("test", SimpleNamespace(), 0)
            def observe(t, start):
                if direction in ("left", "up"):
                    start = 100 - start
                track.region.box = ((start, 10, start + 20, 30) if direction in ("left", "right")
                                    else (10, start, 30, start + 20))
                track.observe(t, direction, (120, 120), 250)

            observe(0, 0)
            self.assertIsNone(track.observed_ns)
            observe(300, 20)
            self.assertEqual(track.deadline_ns, 500)
            observe(350, 60)
            self.assertEqual(track.deadline_ns - 350, 100)
            observe(400, 59)
            self.assertEqual(track.deadline_ns, 450)

    def test_partial_entry_without_a_crop_expires_without_blocking_the_queue(self):
        from factory_vision.camera.conveyor_tracking import ConveyorTracker, REACQUIRE_NS
        from factory_vision.camera.live import ProductRegion

        tracker = ConveyorTracker("right")
        region = ProductRegion((8, 50, 12), (0, 38, 20, 62))
        active, _ = tracker.update([region], 0)
        active[0].observe(0, "right", (120, 120), 250_000_000)
        tracker.update([], 1)
        tracker.update([], REACQUIRE_NS + 2)
        self.assertEqual(tracker.tracks, [])

    def test_single_product_is_cropped_even_without_a_hybrid_model(self):
        for size in [(640, 480), (480, 480)]:
            with self.subTest(size=size):
                frame = Image.new("RGB", size, "#242525")
                draw = ImageDraw.Draw(frame)
                draw.ellipse((144, 140, 216, 220), fill="#ae6922")
                draw.ellipse((162, 155, 198, 205), outline="#edac5f", width=5)
                data = BytesIO()
                frame.save(data, "PNG")
                code, body = self.request("POST", "/api/capture/file?category=hazelnut",
                                          data.getvalue(), content_type="image/png")
                self.assertEqual(code, 201, body)
                left, top, right, bottom = json.loads(body)["analysis_box"]
                self.assertTrue(0 < left < 180 < right < size[0])
                self.assertTrue(0 < top < 180 < bottom < size[1])

    def test_one_upload_creates_three_unique_photo_crops(self):
        frame = Image.new("RGB", (640, 480), "#242525")
        draw = ImageDraw.Draw(frame)
        for x, y in [(220, 368), (286, 140), (372, 296)]:
            draw.ellipse((x - 36, y - 40, x + 36, y + 40), fill="#ae6922")
            draw.ellipse((x - 18, y - 25, x + 18, y + 25), outline="#edac5f", width=5)
        data = BytesIO()
        frame.save(data, "PNG")
        code, body = self.request("POST", "/api/capture/file?category=hazelnut",
                                  data.getvalue(), content_type="image/png")
        self.assertEqual(code, 201, body)
        response = json.loads(body)
        products = response["products"]
        self.assertEqual(len(products), 3)
        self.assertEqual(response["product_id"], products[0]["product_id"])
        self.assertEqual(len({row["product_id"] for row in products}), 3)
        boxes = [json.loads((self.output / row["image_path"]).with_name("capture.json").read_text())["analysis_box"]
                 for row in products]
        self.assertTrue(boxes[0][2] < boxes[2][0])
        self.assertTrue(boxes[1][3] < boxes[0][1])

    def test_moving_belt_waits_for_a_partial_product_to_enter_fully(self):
        run = uuid4().hex

        def send(frame, y):
            image = Image.new("RGB", (320, 240), "#eeeeee")
            draw = ImageDraw.Draw(image)
            draw.ellipse((124, y - 29, 182, y + 29), fill="#303030")
            draw.ellipse((138, y - 16, 168, y + 16), outline="#cccccc", width=5)
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            query = f"category=bottle&live=belt&direction=down&run={run}&frame={frame}"
            code, body = self.request("POST", f"/api/capture/iphone?{query}", jpeg.getvalue())
            self.assertEqual(code, 200, body)
            return json.loads(body)

        at_edge = send(0, 14)
        self.assertEqual(at_edge["new_ids"], [])
        self.assertEqual(len(at_edge["products"]), 1)
        product_id = at_edge["products"][0]["product_id"]
        self.assertEqual(send(1, 44)["new_ids"], [product_id])
        self.assertEqual(send(2, 82)["new_ids"], [])

    def test_hazelnut_shell_mask_excludes_background_and_keeps_dark_cracks(self):
        from factory_vision.camera.frame_selection import hazelnut_shell_mask

        crop = Image.new("RGB", (96, 96), "#34312d")
        draw = ImageDraw.Draw(crop)
        draw.ellipse((12, 14, 82, 80), fill="#b1682c")
        draw.line((38, 28, 49, 65), fill="#302c23", width=4)
        loose = Image.new("L", crop.size, 255)
        mask = hazelnut_shell_mask(crop, loose)
        self.assertEqual(mask.getpixel((5, 40)), 0)
        self.assertEqual(mask.getpixel((44, 48)), 255)
        self.assertEqual(mask.getpixel((12, 45)), 255)

    def test_hazelnut_tracking_ignores_neutral_mousepad_patches(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        empty = Image.new("RGB", (400, 240), "#242525")
        image = empty.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((33, 143, 99, 195), fill="#737068")
        draw.rectangle((258, 22, 315, 72), fill="#696762")
        for x in (144, 325):
            draw.ellipse((x - 27, 93, x + 27, 147), fill="#ae6922")
        for reference in (None, sample_frame(empty)):
            with self.subTest(reference=reference is not None):
                regions = locate_products(image, Category.HAZELNUT, reference)
                self.assertEqual(len(regions), 2)
                for region, x in zip(sorted(regions, key=lambda item: item.circle[0]), (144, 325)):
                    self.assertAlmostEqual(region.circle[0], x, delta=4)

    def test_metal_nut_detection_ignores_background_patches_and_retains_tine_pixels(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        reference = Image.new("RGB", (640, 480), "#7f6f59")
        image = reference.copy()
        draw = ImageDraw.Draw(image)
        # A differently colored surface patch meets the generic size/contrast criteria.
        draw.ellipse((80, 110, 165, 195), fill="#666167")
        draw.ellipse((365, 90, 545, 310), fill="#483d30")
        draw.polygon([(400, 130), (446, 130), (471, 116), (506, 145), (512, 177),
                      (526, 199), (500, 238), (468, 233), (443, 258), (405, 230), (389, 182)],
                     fill="#b5c6ce")
        draw.ellipse((426, 159, 481, 214), fill="#e1e8e9")
        draw.ellipse((435, 166, 474, 207), fill="#25282c")
        regions = locate_products(image, Category.METAL_NUT, sample_frame(reference))
        self.assertEqual(len(regions), 1)
        silhouette = regions[0].silhouette.resize(image.size, Image.Resampling.NEAREST)
        self.assertGreater(silhouette.getpixel((471, 130)), 0)  # The outer tine remains in the mask.
        self.assertEqual(silhouette.getpixel((510, 266)), 0)   # The attached shadow is outside it.
        self.assertEqual(silhouette.getpixel((125, 150)), 0)

    def test_metal_nut_trims_a_long_soft_shadow_even_with_similar_metal_and_shadow_tones(self):
        from factory_vision.camera.live import locate_products, sample_frame
        from factory_vision.domain import Category

        background = Image.new("RGB", (640, 480), (159, 156, 149))
        shadow = Image.new("L", background.size)
        shadow_draw = ImageDraw.Draw(shadow)
        shadow_draw.line((270, 270, 510, 115), fill=255, width=63)
        shadow_draw.ellipse((479, 84, 541, 146), fill=255)
        image = background.copy()
        image.paste((101, 96, 89), mask=shadow.filter(ImageFilter.GaussianBlur(12)))
        draw = ImageDraw.Draw(image)
        draw.polygon([(224, 216), (250, 217), (267, 208), (302, 220), (312, 243), (329, 255),
                      (333, 277), (308, 308), (283, 309), (266, 325), (234, 310), (226, 290),
                      (209, 275), (210, 244)], fill=(82, 83, 79))
        draw.ellipse((244, 244, 295, 295), fill=(208, 198, 178))
        draw.ellipse((250, 250, 289, 289), fill=(28, 28, 26))
        for reference in (None, sample_frame(background)):
            regions = locate_products(image, Category.METAL_NUT, reference)
            self.assertEqual(len(regions), 1)
            self.assertLess(regions[0].box[2], 355)
            mask = regions[0].silhouette.resize(image.size, Image.Resampling.NEAREST)
            self.assertEqual(mask.getpixel((400, 185)), 0)
            self.assertEqual(mask.getpixel((266, 315)), 255)
            self.assertEqual(mask.getpixel((316, 268)), 255)

    def test_empty_reference_tolerates_an_exposure_change_at_the_frame_border(self):
        from factory_vision.camera.live import align_background_light, locate_products, sample_frame
        from factory_vision.domain import Category

        empty = Image.new("RGB", (480, 320), (60, 65, 70))
        brighter = Image.new("RGB", empty.size, (103, 110, 118))
        ImageDraw.Draw(empty).rectangle((32, 68, 112, 152), fill=(35, 40, 45))
        draw = ImageDraw.Draw(brighter)
        draw.rectangle((32, 68, 112, 152), fill=(78, 85, 93))
        draw.ellipse((218, 115, 296, 210), fill=(185, 122, 63))
        reference = sample_frame(empty)
        aligned = align_background_light(sample_frame(brighter), reference)
        self.assertEqual(aligned.getpixel((20, 30)), (78, 85, 93))
        regions = locate_products(brighter, Category.HAZELNUT, reference)
        self.assertEqual(len(regions), 1)
        self.assertAlmostEqual(regions[0].circle[0], 257, delta=4)

    def test_stationary_mode_records_separated_hazelnuts_once_and_accepts_new_arrivals(self):
        run = uuid4().hex

        def send(frame, *centers):
            image = Image.new("RGB", (400, 240), "#242525")
            draw = ImageDraw.Draw(image)
            for x in centers:
                draw.ellipse((x - 28, 90, x + 28, 146), fill="#ae6922")
                draw.ellipse((x - 15, 101, x + 15, 135), outline="#edac5f", width=5)
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            query = f"category=hazelnut&live=belt&direction=stationary&run={run}&frame={frame}"
            code, body = self.request("POST", f"/api/capture/iphone?{query}", jpeg.getvalue())
            self.assertEqual(code, 200, body)
            return json.loads(body)

        first = send(0, 70, 205)
        ids = set(first["new_ids"])
        self.assertEqual(len(ids), 2)
        second = send(1, 72, 205, 335)
        self.assertEqual(len(second["new_ids"]), 1)
        self.assertEqual({row["product_id"] for row in second["products"]}, ids | set(second["new_ids"]))
        self.assertEqual(send(2, 70, 205, 335)["new_ids"], [])
        for frame in range(3, 8):
            send(frame, 205, 335)
        self.assertEqual(send(8, 70, 205, 335)["new_ids"], [])
        send(9, 205, 335)
        from factory_vision.camera.conveyor_tracking import REACQUIRE_NS
        sleep(REACQUIRE_NS / 1_000_000_000 + .03)
        replacement = send(10, 70, 205, 335)
        self.assertEqual(len(replacement["new_ids"]), 1)
        self.assertTrue(ids.isdisjoint(replacement["new_ids"]))
        product_id = replacement["new_ids"][0]
        code, body = self.request("GET", f"/api/captures/{product_id}/evidence")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["inspection_mode"], "stationary")

    def test_belt_records_first_and_selected_crops_and_flushes_a_pending_product(self):
        image = Image.new("RGB", (320, 240), "#eeeeee")
        draw = ImageDraw.Draw(image)
        draw.ellipse((82, 62, 151, 133), fill="#303030")
        draw.ellipse((95, 76, 137, 119), outline="#cccccc", width=5)
        jpeg = BytesIO()
        image.save(jpeg, "JPEG")
        run = uuid4().hex
        query = f"category=bottle&live=belt&direction=right&run={run}&frame=0&policy=fixed"
        code, body = self.request("POST", f"/api/capture/iphone?{query}", jpeg.getvalue())
        self.assertEqual(code, 200, body)
        waiting = json.loads(body)
        self.assertEqual(waiting["new_ids"], [])
        product_id = waiting["products"][0]["product_id"]
        code, body = self.request("POST", f"/api/belt/{run}/finish")
        self.assertEqual((code, json.loads(body)), (200, {"new_ids": [product_id]}))
        self.assertEqual(json.loads(self.request("POST", f"/api/belt/{run}/finish")[1]), {"new_ids": []})
        path = f"/api/captures/{product_id}/evidence"
        code, body = self.request("GET", path)
        self.assertEqual(code, 200)
        details = json.loads(body)
        self.assertEqual(details["selection_reason"], "stopped")
        self.assertEqual(details["first"], details["selected"])
        for stage in ("first", "selected"):
            code, body = self.request("GET", f"{path}/{stage}")
            self.assertEqual(code, 200)
            with Image.open(BytesIO(body)) as crop:
                self.assertLess(crop.width, 100)
        self.assertEqual(self.request("POST", f"{path}/compare")[0], 409)

    def test_adaptive_frame_selection_accounts_for_next_frame_and_inference_budget(self):
        from factory_vision.camera.frame_selection import Candidate, FrameSelection, frame_collection_cutoff

        image = Image.new("RGB", (40, 40))
        mask = Image.new("L", image.size, 255)
        frames = FrameSelection()
        frames.offer(Candidate(image, mask, 0, 0, 0, .1), image, (), ())
        self.assertIsNone(frames.reason("adaptive", 0, 120, 70))
        self.assertEqual(frames.reason("adaptive", 50, 120, 70), "deadline")
        self.assertEqual(frames.reason("first", 0, None, 70), "first")
        self.assertIsNone(frames.reason("fixed", 50, 120, 70))
        self.assertEqual(frames.reason("fixed", 120, 120, 70), "deadline")
        frames.offer(Candidate(image, mask, 1, 60, 0, .3), image, (), ())
        frames.offer(Candidate(image, mask, 2, 90, 0, .2), image, (), ())
        self.assertEqual(frames.reason("adaptive", 90, 160, 70), "candidate_limit")
        self.assertEqual((frames.first.frame, frames.best.frame), (0, 1))
        self.assertEqual(frame_collection_cutoff([0], 210, 80), 130)
        self.assertEqual(frame_collection_cutoff([0, 0], 210, 80), 50)
        self.assertEqual(frame_collection_cutoff([65, 0], 210, 80), 115)

    def test_belt_commits_a_candidate_when_the_camera_stalls(self):
        # Keep the original tight deadline. On a busy host the first frame can
        # already consume 29 ms. Also test an early entry that must arm the timer.
        for left in (100, 24):
            with self.subTest(left=left):
                self.check_stalled_camera(left)

    def check_stalled_camera(self, left):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((left, 72, left+70, 144), fill="#303030")
        draw.ellipse((left+13, 84, left+57, 131), outline="#cccccc", width=5)
        jpeg = BytesIO()
        image.save(jpeg, "JPEG")
        run = uuid4().hex
        path = f"/api/capture/iphone?category=bottle&live=belt&direction=right&run={run}&frame=0&policy=fixed"
        code, body = self.request("POST", path, jpeg.getvalue())
        self.assertEqual(code, 200, body)
        waiting = json.loads(body)
        product_id = waiting["products"][0]["product_id"]
        if left == 24:
            self.assertEqual(waiting["new_ids"], [])
        deadline = monotonic() + 2
        while monotonic() < deadline:
            code, body = self.request("GET", f"/api/captures/{product_id}/evidence")
            if code == 200:
                break
            sleep(.02)
        self.assertEqual(code, 200, body)
        evidence = json.loads(body)
        self.assertEqual(evidence["selection_reason"], "deadline")
        self.assertAlmostEqual(evidence["frame_budget_ms"], 250 * (248-left) / 248 - 40 - 80, places=5)
        self.assertGreaterEqual(evidence["selection_ms"] + .001, evidence["frame_budget_ms"])
        code, body = self.request("POST", f"/api/belt/{run}/finish")
        self.assertEqual(code, 200)
        self.assertEqual(waiting["new_ids"] + json.loads(body)["new_ids"], [product_id])

    def test_fixed_wait_can_choose_a_less_reflective_metal_nut_frame(self):
        from factory_vision.camera.frame_selection import FrameSelection, candidate_frame
        from factory_vision.camera.live import ProductRegion
        from factory_vision.domain import Category

        clean = Image.new("RGB", (96, 96), "#303030")
        silhouette = Image.new("L", clean.size)
        ImageDraw.Draw(silhouette).ellipse((10, 10, 86, 86), fill=255)
        clean.paste((165, 170, 175), mask=silhouette)
        ImageDraw.Draw(clean).ellipse((32, 32, 64, 64), fill="#222222")
        reflected = clean.copy()
        ImageDraw.Draw(reflected).rectangle((20, 25, 43, 40), fill="#efefef")
        region = ProductRegion((48, 48, 38), (10, 10, 87, 87), silhouette)
        box = (0, 0, 96, 96)
        for enabled in (False, True):
            selection = FrameSelection()
            for frame, image in enumerate((reflected, clean)):
                candidate = candidate_frame(image, region, box, frame, frame, 0,
                                            category=Category.METAL_NUT, glare_aware=enabled)
                self.assertIsNone(candidate.issue)
                selection.offer(candidate, image, box, region.circle)
            self.assertEqual(selection.best.frame, int(enabled))

    def test_fixed_wait_reviews_metal_nut_when_only_overexposed_frames_arrive(self):
        image = Image.new("RGB", (320, 240), "#505050")
        draw = ImageDraw.Draw(image)
        draw.ellipse((98, 66, 218, 186), fill="#ffffff")
        draw.ellipse((139, 107, 177, 145), fill="#111111")
        jpeg = BytesIO()
        image.save(jpeg, "JPEG")
        run = uuid4().hex
        path = f"/api/capture/iphone?category=metal_nut&live=belt&direction=stationary&run={run}&frame=0&policy=fixed"
        code, body = self.request("POST", path, jpeg.getvalue())
        self.assertEqual(code, 200, body)
        products = json.loads(body)["products"]
        self.assertEqual(len(products), 1)
        product_id = products[0]["product_id"]
        deadline = monotonic() + 2
        while monotonic() < deadline:
            code, body = self.request("GET", f"/api/captures/{product_id}/evidence")
            if code == 200:
                break
            sleep(.02)
        self.assertEqual(code, 200, body)
        evidence = json.loads(body)
        self.assertEqual((evidence["frame_issue"], evidence["decision"], evidence["score"]),
                         ("frame_glare_excessive", "REVIEW", None))
        self.assertTrue(evidence["glare_aware"])
        self.assertGreater(evidence["selected"]["saturated_fraction"], .08)

    def test_first_policy_records_detected_but_unscoreable_product_when_stopped(self):
        image = Image.new("RGB", (320, 240), "white")
        ImageDraw.Draw(image).ellipse((100, 72, 170, 144), fill="#303030")
        jpeg = BytesIO()
        image.filter(ImageFilter.GaussianBlur(5)).save(jpeg, "JPEG")
        run = uuid4().hex
        path = f"/api/capture/iphone?category=bottle&live=belt&direction=stationary&run={run}&frame=0"
        code, body = self.request("POST", path, jpeg.getvalue())
        self.assertEqual(code, 200, body)
        first = json.loads(body)
        product_id = first["products"][0]["product_id"]
        self.assertEqual(first["new_ids"], [])
        self.assertFalse(first["products"][0]["has_candidate"])
        code, body = self.request("POST", f"/api/belt/{run}/finish")
        self.assertEqual((code, json.loads(body)["new_ids"]), (200, [product_id]))
        code, body = self.request("GET", f"/api/captures/{product_id}/evidence")
        self.assertEqual(code, 200, body)
        row = json.loads(body)
        self.assertEqual((row["frame_issue"], row["decision"], row["score"]),
                         ("frame_quality_insufficient", "REVIEW", None))

    def test_fixed_wait_saves_a_blurry_frame_to_review_when_no_sharp_frame_arrives(self):
        image = Image.new("RGB", (320, 240), "white")
        ImageDraw.Draw(image).ellipse((100, 72, 170, 144), fill="#303030")
        jpeg = BytesIO()
        image.filter(ImageFilter.GaussianBlur(5)).save(jpeg, "JPEG")
        run = uuid4().hex
        path = f"/api/capture/iphone?category=bottle&live=belt&direction=stationary&run={run}&frame=0&policy=fixed"
        code, body = self.request("POST", path, jpeg.getvalue())
        self.assertEqual(code, 200, body)
        waiting = json.loads(body)
        self.assertEqual(waiting["new_ids"], [])
        self.assertEqual(len(waiting["products"]), 1)
        self.assertFalse(waiting["products"][0]["has_candidate"])
        product_id = waiting["products"][0]["product_id"]
        evidence_path = f"/api/captures/{product_id}/evidence"
        deadline = monotonic() + 2
        while monotonic() < deadline:
            code, body = self.request("GET", evidence_path)
            if code == 200:
                break
            sleep(.02)
        self.assertEqual(code, 200, body)
        evidence = json.loads(body)
        self.assertEqual((evidence["frame_issue"], evidence["decision"], evidence["score"]),
                         ("frame_quality_insufficient", "REVIEW", None))
        self.assertEqual(self.request("GET", f"{evidence_path}/selected")[0], 200)
        self.assertEqual(self.request("POST", f"{evidence_path}/compare")[0], 409)
        next_frame = path.replace("&frame=0", "&frame=1")
        code, body = self.request("POST", next_frame, jpeg.getvalue())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["new_ids"], [product_id])
        _, body = self.request("POST", next_frame.replace("&frame=1", "&frame=2"), jpeg.getvalue())
        self.assertEqual(json.loads(body)["new_ids"], [])

    def test_live_crop_centers_small_nuts_and_ignores_a_shadow_or_blurry_frame(self):
        def send(image, category):
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            code, body = self.request("POST", f"/api/capture/iphone?category={category}&live=new", jpeg.getvalue())
            self.assertEqual(code, 200)
            return json.loads(body)

        scene = Image.new("RGB", (640, 480), "#c2c2c2")
        ImageDraw.Draw(scene).rectangle((0, 10, 330, 470), fill="#464646")
        hazelnut = scene.copy()
        ImageDraw.Draw(hazelnut).ellipse((426, 180, 510, 252), fill="#b26829")
        self.assertEqual(send(scene, "hazelnut")["frame_status"], "no_product")
        blurred = send(hazelnut.filter(ImageFilter.GaussianBlur(12)), "hazelnut")
        self.assertEqual(blurred["frame_status"], "blurry")
        self.assertIsNone(blurred["result"])

        metal = Image.new("RGB", (640, 480), "#242424")
        draw = ImageDraw.Draw(metal)
        draw.regular_polygon((468, 216, 41), n_sides=6, fill="#cecfcd")
        draw.ellipse((455, 203, 481, 229), fill="#242424")
        for category, frame in (("hazelnut", hazelnut), ("metal_nut", metal)):
            with self.subTest(category=category):
                payload = send(frame, category)
                self.assertEqual(payload["frame_status"], "analyzed")
                left, top, right, bottom = payload["analysis_box"]
                self.assertAlmostEqual((left + right) / 2, 468, delta=5)
                self.assertAlmostEqual((top + bottom) / 2, 216, delta=5)
                self.assertLess(right - left, 150)
                raw = self.output / payload["result"]["image_path"]
                self.assertEqual(json.loads(raw.with_name("capture.json").read_text())["analysis_box"], payload["analysis_box"])
                with Image.open(raw) as saved:
                    self.assertEqual(saved.size, frame.size)

    def test_live_inspection_uses_the_empty_scene_as_reference(self):
        def send(image, query):
            jpeg = BytesIO()
            image.save(jpeg, "JPEG")
            code, body = self.request("POST", f"/api/capture/iphone?category=bottle&{query}", jpeg.getvalue())
            self.assertEqual(code, 200)
            return json.loads(body)

        scene = Image.new("RGB", (320, 200), "#eeeeee")
        ImageDraw.Draw(scene).rectangle((20, 95, 175, 190), fill="#292929")
        reference = send(scene, "live=reference")["reference"]
        query = f"live=new&reference={reference}"
        self.assertIsNone(send(scene, query)["result"])
        product = scene.copy()
        ImageDraw.Draw(product).ellipse((215, 60, 255, 105), fill="#bf573b")
        record = send(product, query)["result"]
        capture = json.loads((self.output / record["image_path"]).with_name("capture.json").read_text())
        x, y, radius = capture["circle"]
        self.assertAlmostEqual(x, 235, delta=4)
        self.assertAlmostEqual(y, 83, delta=4)
        self.assertGreater(radius, 20)

    def test_android_preview_and_repeated_captures(self):
        code, body = self.request("GET", "/api/preview/android")
        self.assertEqual(code, 200)
        with Image.open(BytesIO(body)) as image:
            self.assertEqual(image.size, (24, 12))
        ids = set()
        for _ in range(2):
            code, body = self.request("POST", "/api/capture/android?category=bottle")
            self.assertEqual(code, 201)
            ids.add(self.assert_capture(body, "android"))
        self.assertEqual(len(ids), 2)

    def test_camera_errors_and_invalid_requests_do_not_save_a_frame(self):
        existing = list(self.output.glob("*/capture.json"))
        self.assertEqual(self.request("POST", "/api/capture/industrial?category=bottle")[0], 503)
        self.assertEqual(self.request("POST", "/api/capture/iphone?category=bottle", b"broken")[0], 503)
        self.assertEqual(self.request("POST", "/api/capture/android?category=invalid")[0], 400)
        self.assertEqual(self.request("POST", "/api/capture/android?category=bottle", origin="http://example.com")[0], 403)
        self.assertEqual(list(self.output.glob("*/capture.json")), existing)

    def test_android_feed_rejects_urls_outside_the_local_network(self):
        from factory_vision.camera.sources import AndroidCamera

        for url in ("http://203.0.113.9:8080", "http://example.com", "https://192.168.1.5"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                AndroidCamera(url)

    def test_industrial_adapter_selects_a_camera_and_honors_trigger_mode(self):
        from factory_vision.camera.sources import IndustrialCamera

        factory = MagicMock()
        target = MagicMock()
        target.GetSerialNumber.return_value = "selected"
        other = MagicMock()
        other.GetSerialNumber.return_value = "other"
        factory.EnumerateDevices.return_value = [other, target]
        pylon = MagicMock()
        pylon.TlFactory.GetInstance.return_value = factory
        camera = pylon.InstantCamera.return_value.__enter__.return_value
        result = camera.RetrieveResult.return_value.__enter__.return_value
        result.GrabSucceeded.return_value = True
        sdk = SimpleNamespace(pylon=pylon, genicam=SimpleNamespace(GenericException=RuntimeError))
        with patch.dict(sys.modules, {"numpy": ModuleType("numpy"), "pypylon": sdk}):
            for trigger, expected_source in (("software", "Software"), ("hardware", "Line2")):
                with self.subTest(trigger=trigger), patch(
                    "factory_vision.camera.sources.Image.fromarray",
                    return_value=Image.new("RGB", (24, 12)),
                ):
                    camera.reset_mock()
                    data = IndustrialCamera("selected", trigger, "Line2").capture()
                    with Image.open(BytesIO(data)) as image:
                        self.assertEqual(image.size, (24, 12))
                    factory.CreateDevice.assert_called_with(target)
                    camera.StartGrabbingMax.assert_called_once_with(1)
                    self.assertEqual(camera.TriggerSource.Value, expected_source)
                    self.assertEqual(camera.ExecuteSoftwareTrigger.call_count, trigger == "software")
                    camera.StopGrabbing.assert_called_once()

            camera.reset_mock()
            result.IsValid.return_value = False
            industrial = IndustrialCamera("selected", "hardware", "Line2")
            self.assertIsNone(industrial.poll_trigger())
            camera.RetrieveResult.assert_called_once_with(1000, pylon.TimeoutHandling_Return)
            camera.StopGrabbing.assert_called_once()

    def test_exports_include_records_outside_the_recent_history(self):
        first_id = None
        for _ in range(51):
            code, payload = self.request("POST", "/api/capture/file?category=bottle", self.jpeg)
            self.assertEqual(code, 201)
            if first_id is None:
                first_id = json.loads(payload)["product_id"]
        _, recent_payload = self.request("GET", "/api/results")
        self.assertEqual(len(json.loads(recent_payload)["records"]), 50)
        self.assertNotIn(first_id, {row["product_id"] for row in json.loads(recent_payload)["records"]})
        _, json_payload = self.request("GET", "/api/results.json")
        _, csv_payload = self.request("GET", "/api/results.csv")
        json_ids = [row["product_id"] for row in json.loads(json_payload)]
        csv_ids = [row["product_id"] for row in csv.DictReader(StringIO(csv_payload.decode("utf-8")))]
        self.assertEqual(json_ids, csv_ids)
        self.assertIn(first_id, json_ids)

    def test_adaptive_policy_requires_moving_conveyor(self):
        frame = BytesIO()
        Image.new("RGB", (320, 240), "#242525").save(frame, "JPEG")
        for direction, expected in (("stationary", 400), ("right", 200)):
            query = (f"category=hazelnut&live=belt&direction={direction}&run={uuid4().hex}"
                     "&frame=0&policy=adaptive&video_time_us=0")
            status, body = self.request("POST", f"/api/capture/video?{query}", frame.getvalue())
            self.assertEqual(status, expected, body)
