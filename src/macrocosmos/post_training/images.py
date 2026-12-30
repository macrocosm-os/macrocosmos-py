"""Images as prompts and training data carry them: a PNG or JPEG file, and how many
tokens the base model reads it as.

The count depends on the image's size alone, so it's worked out here from the file's
header and the model's published image settings: no torch, no Pillow, no decoding.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
from functools import lru_cache
from typing import Any, Dict, List, Tuple

from .errors import NotSupportedError
from .types import ImageChunk

# The token a run of which stands for an image in a prompt, on every Qwen model.
IMAGE_TOKEN = "<|image_pad|>"

_PNG = b"\x89PNG\r\n\x1a\n"
# Pillow modes PNG can't hold, and the conversions to the nearest one it can: alpha
# kept (premultiplied made straight), 16-bit kept 16-bit (by way of 32-bit, which
# Pillow converts each byte order from).
_PNG_CONVERSIONS: Dict[str, Tuple[str, ...]] = {
    "RGBa": ("RGBA",),
    "PA": ("RGBA",),
    "La": ("LA",),
    "I;16L": ("I", "I;16"),
    "I;16B": ("I", "I;16"),
    "I;16N": ("I", "I;16"),
}
# transformers' Qwen2-VL image processor's own defaults, for what a config leaves out.
_DEFAULTS = {
    "patch_size": 14,
    "merge_size": 2,
    "min_pixels": 56 * 56,
    "max_pixels": 28 * 28 * 1280,
}
_JPEG = b"\xff\xd8"
# JPEG's markers that hold a size (the starts of frame), and those a length follows.
_JPEG_FRAMES = (frozenset(range(0xC0, 0xD0)) | {0xDE}) - {0xC4, 0xC8, 0xCC}
_JPEG_SEGMENTS = (frozenset(range(0xC0, 0xF0)) | {0xFE}) - {0xC8, *range(0xD0, 0xDA)}
# The image processors' own limit on how long and thin an image may be.
_MAX_ASPECT_RATIO = 200


def image_chunk(image: Any, base_model: str) -> ImageChunk:
    """`image` as `base_model` reads it: a PNG or JPEG file's bytes or path, or a
    Pillow image (sent as PNG). The image settings are the base model's own, as the
    trainer and the samplers read them, whichever repo its tokenizer comes from."""
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            data = f.read()
    elif hasattr(image, "save"):
        data = _png_of(image)
    else:
        data = bytes(image)
    if data.startswith(_PNG):
        fmt, sizes = "png", _png_sizes
    elif data.startswith(_JPEG):
        fmt, sizes = "jpeg", _jpeg_sizes
    else:
        raise ValueError("an image is a PNG or JPEG file: convert other formats first")
    try:
        found = sizes(data)
    except (IndexError, struct.error):
        found = []
    # A file that states two sizes is refused by the gateway: decoders disagree on it.
    if len(found) != 1 or 0 in found[0]:
        raise ValueError(f"the image is not a readable {fmt} file")
    [(width, height)] = found
    return ImageChunk(
        data=data,
        format=fmt,
        expected_tokens=_token_count(width, height, **_settings(base_model)),
    )


def _png_of(image: Any) -> bytes:
    """A Pillow image as a PNG file, as it is: 16-bit kept 16-bit. A mode PNG can't
    hold is converted to the nearest one it can, keeping transparency and depth
    (`_PNG_CONVERSIONS`); anything else (CMYK, YCbCr, float) to RGB."""
    buffer = io.BytesIO()
    try:
        image.save(buffer, "PNG")
    except (OSError, ValueError, KeyError):
        for mode in _PNG_CONVERSIONS.get(getattr(image, "mode", ""), ("RGB",)):
            image = image.convert(mode)
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
    return buffer.getvalue()


@lru_cache(maxsize=8)
def _settings(base_model: str) -> Dict[str, int]:
    """The model's image settings, from its Hugging Face repo, read as transformers'
    Qwen2-VL image processor reads them."""
    from huggingface_hub import hf_hub_download  # transformers depends on it
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        path = hf_hub_download(base_model, "preprocessor_config.json")
    except LocalEntryNotFoundError:
        raise  # offline and not cached: says nothing about the model
    except EntryNotFoundError as e:
        raise NotSupportedError(f"{base_model} doesn't take images") from e
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    kind = str(config.get("image_processor_type"))
    if not kind.startswith("Qwen2VLImageProcessor"):  # Qwen3.5 to 4 use it too
        raise NotSupportedError(
            f"{base_model}'s images ({kind}) can't be counted here: make a "
            "types.ImageChunk with expected_tokens from its image processor"
        )
    # As transformers reads them: `size`, then the older top-level `min_pixels` and
    # `max_pixels` over it, and the processor's defaults for what a config leaves out.
    size = config.get("size", {})
    if not isinstance(size, dict):
        size = None  # unreadable: refused below
    settings = {
        "patch_size": config.get("patch_size", _DEFAULTS["patch_size"]),
        "merge_size": config.get("merge_size", _DEFAULTS["merge_size"]),
        "min_pixels": _first(
            config.get("min_pixels"),
            (size or {}).get("shortest_edge"),
            _DEFAULTS["min_pixels"],
        ),
        "max_pixels": _first(
            config.get("max_pixels"),
            (size or {}).get("longest_edge"),
            _DEFAULTS["max_pixels"],
        ),
    }
    if size is None or not all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0
        for v in settings.values()
    ):
        raise NotSupportedError(
            f"{base_model}'s image settings can't be read here: make a "
            "types.ImageChunk with expected_tokens from its image processor"
        )
    return {
        "unit": settings["patch_size"] * settings["merge_size"],
        "min_pixels": settings["min_pixels"],
        "max_pixels": settings["max_pixels"],
    }


def _first(*values: Any) -> Any:
    return next(v for v in values if v is not None)


def _token_count(
    width: int, height: int, *, unit: int, min_pixels: int, max_pixels: int
) -> int:
    """How many tokens an image takes: one per `unit` x `unit` square, once its sides
    are rounded to whole squares and its area is brought within the model's limits
    (`smart_resize` in transformers' Qwen2-VL image processor)."""
    if max(width, height) > _MAX_ASPECT_RATIO * min(width, height):
        raise ValueError(
            f"a {width}x{height} image is too long and thin: "
            f"at most {_MAX_ASPECT_RATIO} to 1"
        )
    across, down = round(width / unit), round(height / unit)
    pixels = across * down * unit**2
    if pixels > max_pixels:
        shrink = math.sqrt(width * height / max_pixels)
        across = max(1, math.floor(width / shrink / unit))
        down = max(1, math.floor(height / shrink / unit))
    elif pixels < min_pixels:
        grow = math.sqrt(min_pixels / (width * height))
        across = math.ceil(width * grow / unit)
        down = math.ceil(height * grow / unit)
    return across * down


def _png_sizes(file: bytes) -> List[Tuple[int, int]]:
    """Every width and height stated before a PNG's pixels."""
    sizes = []
    at = len(_PNG)
    while (kind := file[at + 4 : at + 8]) not in (b"", b"IDAT", b"IEND"):
        if kind == b"IHDR":
            sizes.append(struct.unpack(">II", file[at + 8 : at + 16]))
        at += 12 + struct.unpack(">I", file[at : at + 4])[0]
    return sizes


def _jpeg_sizes(file: bytes) -> List[Tuple[int, int]]:
    """Every width and height stated before a JPEG's pixels."""
    sizes = []
    at = len(_JPEG)
    while at < len(file):
        marker = file[at + 1]
        if file[at] == marker == 0xFF:  # padding before a marker
            at += 1
            continue
        if file[at] != 0xFF or marker not in _JPEG_SEGMENTS:
            return []
        if marker == 0xDA:  # the pixels
            break
        if marker in _JPEG_FRAMES:
            height, width = struct.unpack(">HH", file[at + 5 : at + 9])
            sizes.append((width, height))
        at += 2 + struct.unpack(">H", file[at + 2 : at + 4])[0]
    return sizes
