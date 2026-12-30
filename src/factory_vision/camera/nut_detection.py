"""Identify metal nuts by their bore and trim cast shadows."""

from math import atan2, hypot, tau
from statistics import median

from ..vision.bore import bore_interior
from .components import filled_outline, product_candidates


def metal_nut_candidates(candidates, sample, reference):
    """Require a bore and refine the outer contour using the metal's local color."""
    width, height = sample.size
    pixels, base = sample.load(), reference.load()
    products = []
    for component, (left, top, right, bottom) in candidates:
        # A padded, filled mask lets the bore detector examine the dark opening.
        box = (max(0, left - 2), max(0, top - 2), min(width, right + 2), min(height, bottom + 2))
        outline = filled_outline(component, sample.size)
        l, t, r, b = bore_interior(sample.crop(box), outline.crop(box)).getbbox() or (0, 0, 0, 0)
        if min(r - l, b - t) < 4:
            continue
        cx, cy = (l + r) / 2 + box[0], (t + b) / 2 + box[1]
        rx, ry = (r - l) / 2, (b - t) / 2
        ring = [tuple(pixels[x, y][i] - base[x, y][i] for i in range(3))
                for y, x in component if 1.3**2 <= ((x + .5 - cx) / rx)**2 + ((y + .5 - cy) / ry)**2 <= 1.9**2]
        if not ring:
            continue
        color_axis = tuple(median(channel) for channel in zip(*ring))
        strength = sum(channel * channel for channel in color_axis)
        foreground = set(component)
        if strength >= 18**2:
            foreground = {
                (y, x) for y, x in foreground
                if sum((pixels[x, y][i] - base[x, y][i]) * color_axis[i] for i in range(3)) >= .34 * strength
            }
        parts = [part for part in product_candidates(foreground, width, height, include_edges=True)
                 if part[1][0] < cx < part[1][2] and part[1][1] < cy < part[1][3]]
        part = max(parts, key=lambda item: len(item[0]), default=(component, (left, top, right, bottom)))
        products.append(trim_metal_nut_shadow(part, sample, (cx, cy)))
    return products


def trim_metal_nut_shadow(candidate, sample, center):
    """Remove an extended one-sided projection relative to the bore-centered metal body."""
    component, _ = candidate
    cx, cy = center
    sector_count = 24
    extent = [0.0] * sector_count
    tips = [None] * sector_count
    observations = []
    for y, x in component:
        dx, dy = x + .5 - cx, y + .5 - cy
        sector = int((atan2(dy, dx) % tau) * sector_count / tau) % sector_count
        radius = hypot(dx, dy)
        if radius > extent[sector]:
            extent[sector] = radius
            tips[sector] = x, y, dx / radius, dy / radius
        observations.append((y, x, sector, radius))
    typical = median(extent)
    long = {i for i, radius in enumerate(extent) if radius > 1.65 * typical}
    # Require a wide, strongly elongated tail. An isolated bent tine must not trigger trimming.
    longest = max(extent)
    if not typical or longest < 2.2 * typical:
        return candidate
    width, height = sample.size
    pixels = sample.load()
    soft = set()
    for i in long:
        x, y, dx, dy = tips[i]
        ray = [(round(x + offset * dx), round(y + offset * dy)) for offset in (-1, 0, 1, 2)]
        if all(0 <= x < width and 0 <= y < height for x, y in ray):
            steps = [max(abs(a - b) for a, b in zip(pixels[before], pixels[after]))
                     for before, after in zip(ray, ray[1:])]
            if max(steps) <= 16:
                soft.add(i)
    if not any(all((i + shift) % sector_count in soft for shift in range(3)) for i in soft):
        return candidate
    # Include both shoulders of that projection, keeping the non-elongated metal outline intact.
    shoulders = {(i + shift) % sector_count for i in soft for shift in (-1, 1)}
    affected = soft | (shoulders - long)
    limit = 1.22 * typical + 1
    trimmed = {(y, x) for y, x, sector, radius in observations if sector not in affected or radius <= limit}
    parts = [part for part in product_candidates(trimmed, *sample.size, include_edges=True)
             if part[1][0] < cx < part[1][2] and part[1][1] < cy < part[1][3]]
    return max(parts, key=lambda part: len(part[0]), default=candidate)
