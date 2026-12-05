"""Read a single frame from an Android endpoint or an industrial camera."""

from http.client import HTTPConnection, HTTPException
from io import BytesIO
from ipaddress import IPv4Address, IPv4Network
from threading import Lock
from urllib.parse import urlsplit

from PIL import Image


MAX_FRAME_BYTES = 24 * 1024 * 1024
LOCAL_NETWORKS = tuple(
    IPv4Network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")
)


class CaptureError(RuntimeError):
    """A camera did not deliver a usable frame."""


class AndroidCamera:
    """Request a JPEG snapshot directly over a private IPv4 network."""

    def __init__(self, url: str):
        endpoint = urlsplit(url)
        if (
            endpoint.scheme != "http" or not endpoint.hostname
            or endpoint.username is not None or endpoint.query or endpoint.fragment
        ):
            raise ValueError("Use a local HTTP camera URL, such as http://192.168.1.20:8080")
        address = IPv4Address(endpoint.hostname)
        if not any(address in network for network in LOCAL_NETWORKS):
            raise ValueError("The Android camera must use a private IPv4 address")
        self.host = str(address)
        self.port = endpoint.port if endpoint.port is not None else 80
        self.path = endpoint.path if endpoint.path not in ("", "/") else "/shot.jpg"

    def capture(self) -> bytes:
        connection = HTTPConnection(self.host, self.port, timeout=3)
        try:
            connection.request("GET", self.path, headers={"Accept": "image/jpeg"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise CaptureError(f"Android camera returned HTTP {response.status}")
                data = response.read(MAX_FRAME_BYTES + 1)
        except (OSError, HTTPException) as error:
            raise CaptureError(f"Android camera is unreachable: {error}") from error
        finally:
            connection.close()
        if len(data) > MAX_FRAME_BYTES or not data.startswith(b"\xff\xd8"):
            raise CaptureError("Expected a JPEG snapshot. Check the Android snapshot URL.")
        return data


class IndustrialCamera:
    """Acquire one frame from a Basler area-scan camera via the local pylon SDK."""

    def __init__(self, serial: str, trigger: str, line: str):
        try:
            import numpy  # pypylon uses NumPy to expose converted pixel arrays.
            from pypylon import genicam, pylon
        except ImportError as error:
            raise CaptureError("Install the Basler pylon SDK and the pypylon and numpy packages.") from error
        self.pylon = pylon
        self.sdk_error = genicam.GenericException
        self.serial = serial
        self.trigger = trigger
        self.line = line
        self.lock = Lock()

    def capture(self) -> bytes:
        with self.lock:
            try:
                return self._capture()
            except self.sdk_error as error:
                raise CaptureError(f"Industrial camera capture failed: {error}") from error

    def poll_trigger(self):
        with self.lock:
            try:
                return self._capture(poll=True)
            except self.sdk_error as error:
                raise CaptureError(f"Industrial camera capture failed: {error}") from error

    def _capture(self, poll=False):
        pylon = self.pylon
        factory = pylon.TlFactory.GetInstance()
        devices = [
            info for info in factory.EnumerateDevices()
            if not self.serial or info.GetSerialNumber() == self.serial
        ]
        if len(devices) != 1:
            raise CaptureError("Connect one area-scan camera or select its serial with --serial.")
        with pylon.InstantCamera(factory.CreateDevice(devices[0])) as camera:
            camera.Open()
            self._configure_trigger(camera)
            camera.StartGrabbingMax(1)
            try:
                if self.trigger == "software":
                    camera.WaitForFrameTriggerReady(3000, pylon.TimeoutHandling_ThrowException)
                    camera.ExecuteSoftwareTrigger()
                timeout = 1000 if poll else 12000 if self.trigger == "hardware" else 3000
                handling = pylon.TimeoutHandling_Return if poll else pylon.TimeoutHandling_ThrowException
                grabbed = camera.RetrieveResult(timeout, handling)
                if poll and grabbed is None:
                    return None
                with grabbed as result:
                    if poll and not result.IsValid():
                        return None
                    if not result.GrabSucceeded():
                        raise CaptureError(f"Industrial frame failed: {result.GetErrorDescription()}")
                    converter = pylon.ImageFormatConverter()
                    converter.OutputPixelFormat = pylon.PixelType_RGB8packed
                    converted = converter.Convert(result)
                    image = Image.fromarray(converted.GetArray())
                    output = BytesIO()
                    image.save(output, format="PNG")
                    return output.getvalue()
            finally:
                if camera.IsGrabbing():
                    camera.StopGrabbing()

    def _configure_trigger(self, camera) -> None:
        camera.TriggerSelector.Value = "FrameStart"
        camera.TriggerMode.Value = "Off"
        if self.trigger != "free-run":
            camera.TriggerSource.Value = "Software" if self.trigger == "software" else self.line
            if self.trigger == "hardware":
                camera.TriggerActivation.Value = "RisingEdge"
            camera.TriggerMode.Value = "On"
