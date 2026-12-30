"""Connected components and filled product silhouettes."""

from PIL import Image, ImageDraw, ImageOps


def filled_outline(component, size):
    silhouette = Image.new("L", size)
    ImageDraw.Draw(silhouette).point([(x, y) for y, x in component], fill=255)
    padded = ImageOps.expand(silhouette, 1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)
    return padded.crop((1, 1, size[0] + 1, size[1] + 1)).point(lambda value: 0 if value == 128 else 255)


def product_candidates(foreground, width, height, *, include_edges):
    minimum = max(24, width * height * .003)
    candidates = []
    while foreground:
        component = [foreground.pop()]
        for y, x in component:
            for neighbor in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if neighbor in foreground:
                    foreground.remove(neighbor)
                    component.append(neighbor)
        if not minimum <= len(component) <= .78 * width * height:
            continue
        ys, xs = zip(*component)
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        span_x, span_y = right - left + 1, bottom - top + 1
        if not include_edges and (left == 0 or top == 0 or right == width - 1 or bottom == height - 1):
            continue
        if min(span_x, span_y) < max(5, .42 * max(span_x, span_y)):
            continue
        if len(component) < .22 * span_x * span_y:
            continue
        candidates.append((component, (left, top, right + 1, bottom + 1)))
    return candidates
