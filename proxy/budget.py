"""Size 1–4 stills for Qwen4 (16-pixel patch, 2x spatial merge).

plan_sizes accepts (width, height) pairs in display/EXIF orientation. Every
returned canvas is on the 32-pixel lattice and within the processor's min/max
area, so the processor's subsequent smart_resize is an identity operation.
"""

from math import ceil, isqrt, sqrt

GRID = 32
MIN_TOKENS = 64
MAX_TOKENS = 1024
MAX_IMAGES = 4
MAX_RATIO = 200


def _demand(width, height, limit):
    if min(width, height) <= 0 or max(width, height) > MAX_RATIO * min(width, height):
        raise ValueError(
            "image dimensions must be positive with aspect ratio at most 200:1"
        )
    w = max(1, round(width / GRID))
    h = max(1, round(height / GRID))
    if w * h < MIN_TOKENS:
        # The reference processor upsizes tiny images and rounds both axes up.
        factor = sqrt(MIN_TOKENS / (width * height))
        w, h = ceil(width * factor), ceil(height * factor)
    return min(
        limit, max(MIN_TOKENS, w * h, ceil(max(width, height) / min(width, height)))
    )


def _waterfill(demands, total):
    # Share equally among unsatisfied images. Small images donate unused tiles.
    granted = [0] * len(demands)
    order = sorted(range(len(demands)), key=demands.__getitem__)
    for i, index in enumerate(order):
        granted[index] = min(demands[index], total // (len(order) - i))
        total -= granted[index]
    return granted


def _canvas(width, height, grant):
    # Maximize the unwarped content's scale within the tile grant, then minimize padding.
    short, long = sorted((width, height))
    best = None
    for a in range(1, isqrt(grant) + 1):
        max_b = min(grant // a, MAX_RATIO * a)
        b = max((MIN_TOKENS + a - 1) // a, min(max_b, (a * long + short - 1) // short))
        if b < a or b > max_b:
            continue
        key = (min(a * long, b * short), -a * b)
        if best is None or key > best[0]:
            best = (key, a, b)
    if best is None:
        raise ValueError("token grant is too small for the processor")
    _, a, b = best
    return (b * GRID, a * GRID) if width >= height else (a * GRID, b * GRID)


def plan_sizes(sizes, max_tokens=MAX_TOKENS):
    """Return per-image canvas sizes, in input order, with a hard summed visual-token cap."""
    sizes = list(sizes)
    if not 1 <= len(sizes) <= MAX_IMAGES:
        raise ValueError("expected one to four still images per request")
    if (
        type(max_tokens) is not int
        or not MIN_TOKENS * len(sizes) <= max_tokens <= MAX_TOKENS
    ):
        raise ValueError(
            "budget must cover each image's 64-token floor and be at most 1024"
        )
    demands = []
    for width, height in sizes:
        if type(width) is not int or type(height) is not int:
            raise ValueError("image dimensions must be integers")
        demands.append(_demand(width, height, max_tokens))
    return [
        _canvas(w, h, grant)
        for (w, h), grant in zip(sizes, _waterfill(demands, max_tokens))
    ]


def fit_to_size(image, size):
    """Fit an already EXIF-oriented PIL image on a white RGB canvas without distortion."""
    from PIL import Image, ImageOps

    fitted = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    if fitted.mode == "RGB" and fitted.size == size:
        return fitted
    rgba = fitted.convert("RGBA")
    canvas = Image.new("RGB", size, "white")
    pos = ((size[0] - rgba.width) // 2, (size[1] - rgba.height) // 2)
    canvas.paste(rgba, pos, rgba.getchannel("A"))
    return canvas


def resize_for_budget(images, max_tokens=MAX_TOKENS):
    """EXIF-orient 1–4 PIL images, plan their sizes together, then preserve their order."""
    from PIL import ImageOps

    images = [ImageOps.exif_transpose(im) for im in images]
    return [
        fit_to_size(im, size)
        for im, size in zip(images, plan_sizes([im.size for im in images], max_tokens))
    ]
