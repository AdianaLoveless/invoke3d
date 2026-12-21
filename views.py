"""Turnaround layouts in camera order, shared by coarse and refinement stages."""
from PIL import Image, ImageOps

MODES = ("VecShape", "TRELLIS.2", "Pixal3D strip", "Pixal3D grid", "Pixal3D separate")
CAMERAS = ("front", "left", "back", "right")


def strip_cuts(image):
    """Find blank gutters even if a side view takes less room than the front.

    Use equal tiles on photographic backgrounds, ambiguous sheets, or a
    supplied strip of four abutting frames. Never crop foreground to a box here.
    """
    import numpy as np

    width, height = image.size
    reduced = image.convert("RGBA")
    reduced.thumbnail((2048, 512), Image.Resampling.BOX)
    rgba = np.asarray(reduced, dtype=np.int16)
    h, w = rgba.shape[:2]
    equal = [round(width * k / 4) for k in range(5)]
    if w < 64 or h < 8:
        return equal
    if (rgba[:, :, 3] < 32).mean() > .10:
        fg = rgba[:, :, 3] > 64
    else:
        rgb = rgba[:, :, :3]
        border = np.concatenate((rgb[0], rgb[-1]))
        bg = np.median(border, axis=0)
        if (np.max(abs(border - bg), axis=1) > 30).mean() > .35:
            return equal
        fg = np.max(abs(rgb - bg), axis=2) > 24
    empty = fg.sum(axis=0) <= h // 150
    edges = np.flatnonzero(np.diff(np.r_[False, empty, False].astype(np.int8)))
    runs = [(int(b - a), (int(a) + int(b)) // 2) for a, b in edges.reshape(-1, 2)
            if a > 0 and b < w and b-a >= max(2, w//240)]
    if len(runs) < 3:
        return equal
    divs = sorted(mid for _, mid in sorted(runs, reverse=True)[:3])
    parts = [0, *divs, w]
    if any(not .11 <= (b-a)/w <= .4 or fg[:, a:b].mean() < .01
           for a, b in zip(parts, parts[1:])):
        return equal
    return [0, *(round(x / w * width) for x in divs), width]


def split_sheet(image, mode):
    src = ImageOps.exif_transpose(image)
    w, h = src.size
    if mode == "Pixal3D strip":
        if w < 128 or h < 32 or w <= h:
            raise ValueError("Use a wide strip of four views in front, left, back, right order. "
                             "Choose 2 × 2 for a square sheet.")
        cuts = strip_cuts(src)
        boxes = [(x, 0, end, h) for x, end in zip(cuts, cuts[1:])]
    elif mode == "Pixal3D grid":
        boxes = [(0, 0, w//2, h//2), (w//2, 0, w, h//2),
                 (0, h//2, w//2, h), (w//2, h//2, w, h)]
    else:
        raise ValueError("Select a strip or a 2 × 2 sheet.")
    if any(min(x1-x0, y1-y0) < 32 for x0, y0, x1, y1 in boxes):
        raise ValueError("Each view needs at least 32 pixels on each side.")
    return [src.crop(box) for box in boxes]


def unpack(image, guide, mode, sides=None):
    """Color and guide lists in matching order. No camera is synthesized."""
    if mode not in MODES:
        raise ValueError("Unknown shape source.")
    if mode == "Pixal3D separate":
        if sides is None or len(sides) != 3 or any(item is None for item in sides):
            raise ValueError("Pixal3D needs four images. Set the front, left, back and right views.")
        colors = [image, *sides]
        return colors, [guide or image, *sides]
    if mode.startswith("Pixal3D"):
        colors = split_sheet(image, mode)
        return colors, split_sheet(guide, mode) if guide else colors
    return [image], [guide or image]
