import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from factory_vision.camera.station_models import _verified_file


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model"
        self.url = "https://example.org/asset"
        self.digest = hashlib.sha256(b"bank").hexdigest()

    def fetch(self, offline=False):
        return _verified_file(self.path, self.url, 4, self.digest, offline)

    def response(self, data):
        stream = io.BytesIO(data)
        stream.geturl = lambda: self.url
        return stream

    @patch("factory_vision.camera.station_models.urlopen")
    def test_cache_and_repair(self, request):
        request.side_effect = [self.response(b"bank"), self.response(b"bank")]
        self.assertEqual(self.fetch().read_bytes(), b"bank")
        self.fetch()
        self.fetch(offline=True)
        request.assert_called_once()
        self.path.write_bytes(b"xxxx")
        with self.assertRaises(OSError):
            self.fetch(offline=True)
        request.assert_called_once()
        self.assertEqual(self.fetch().read_bytes(), b"bank")
        self.assertEqual(request.call_count, 2)

    @patch("factory_vision.camera.station_models.urlopen")
    def test_invalid_download_never_installed(self, request):
        for data in (b"ba", b"xxxx", b"bank!"):
            request.return_value = self.response(data)
            with self.assertRaises(OSError):
                self.fetch()
            self.assertEqual(list(self.path.parent.iterdir()), [])

    @patch("factory_vision.camera.station_models.urlopen")
    def test_offline_missing(self, request):
        with self.assertRaises(OSError):
            self.fetch(offline=True)
        request.assert_not_called()
