"""Decode and store captures with metadata suitable for a later scorer."""

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from ..domain import Category
from .sources import CaptureError


def decode_frame(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 25_000_000:
                raise CaptureError("Camera frames must be 25 megapixels or smaller.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise CaptureError("The camera returned an unreadable JPEG or PNG frame.") from error


def save_capture(root: Path, image: Image.Image, category: Category, source: str, product_id: str, circle=None,
                 analysis_box=None, *, evidence=None, anomaly_regions=()) -> dict:
    saved_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    metadata = {
        "product_id": product_id,
        "category": category.value,
        "source": source,
        "saved_at": saved_at,
        "image_path": f"{product_id}/frame.png",
        "width": image.width,
        "height": image.height,
    }
    if circle is not None:
        metadata["circle"] = circle
    if analysis_box is not None:
        metadata["analysis_box"] = analysis_box
    if anomaly_regions:
        metadata["anomaly_regions"] = anomaly_regions
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / product_id
        staged.mkdir()
        # Rebuild pixels to omit camera metadata from the stored RGB frame.
        clean = Image.frombytes("RGB", image.size, image.tobytes())
        clean.save(staged / "frame.png")
        (staged / "capture.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if evidence is not None:
            summary, first, selected, *extra = evidence
            for view in extra:
                view.crop.save(staged / f"shell-{view.frame}.png")
                view.mask.save(staged / f"shell-{view.frame}-mask.png")
            first.crop.save(staged / "first.png")
            first.mask.save(staged / "first-mask.png")
            selected.mask.save(staged / "selected-mask.png")
            (staged / "evidence.json").write_text(json.dumps(summary, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(root / product_id)
    return metadata
