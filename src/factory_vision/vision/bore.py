"""Identify an enclosed dark bore while preserving its metal rim."""

from PIL import Image, ImageChops, ImageDraw, ImageFilter


def _percentile(histogram, fraction):
    count = sum(histogram)
    if not count:
        return 0
    rank = fraction * (count - 1)
    lower_rank = int(rank)
    lower_value = None
    cumulative = 0
    for value, frequency in enumerate(histogram):
        cumulative += frequency
        if lower_value is None and cumulative > lower_rank:
            lower_value = value
        if cumulative > rank:
            return lower_value + (value - lower_value) * (rank - lower_rank)
    return lower_value


def bore_interior(image: Image.Image, foreground: Image.Image) -> Image.Image:
    sample = image.convert("L")
    sample.thumbnail((128, 128), Image.Resampling.BOX)
    gray = sample.filter(ImageFilter.GaussianBlur(.8))
    allowed = foreground.resize(sample.size, Image.Resampling.NEAREST).point(lambda value: 255 if value else 0)
    width, height = sample.size
    excluded = Image.new("L", sample.size)
    if allowed.getbbox() is None:
        return excluded.resize(image.size)

    cutoff = max(38, min(90, _percentile(gray.histogram(allowed), .5) * .60))
    dark = ImageChops.multiply(gray.point(lambda value: 255 if value <= cutoff else 0), allowed)
    best = 0
    for y in range(round(height * .22), round(height * .78), 3):
        for x in range(round(width * .18), round(width * .82), 3):
            if dark.getpixel((x, y)) != 255:
                continue
            ImageDraw.floodfill(dark, (x, y), 128)
            region = dark.point(lambda value: 255 if value == 128 else 0)
            dark.paste(64, mask=region)
            left, top, right, bottom = region.getbbox()
            span_x, span_y = right - left, bottom - top
            area = region.histogram()[255]
            if (not .004 * width * height <= area <= .16 * width * height
                    or not .64 <= span_x / span_y <= 1.56
                    or area < .60 * span_x * span_y
                    or not (.13 * width < left < right < .87 * width
                            and .13 * height < top < bottom < .87 * height)):
                continue
            rim_width = max(2, round(min(span_x, span_y) * .20))
            rim = ImageChops.subtract(region.filter(ImageFilter.MaxFilter(2 * rim_width + 1)), region)
            if ImageChops.multiply(rim, allowed).histogram()[255] < .85 * rim.histogram()[255]:
                continue
            contrast = _percentile(gray.histogram(rim), .25) - _percentile(gray.histogram(region), .5)
            if contrast >= 16 and area * contrast > best:
                best = area * contrast
                excluded = region
    return excluded.resize(image.size, Image.Resampling.NEAREST)
