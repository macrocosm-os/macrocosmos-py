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
_JPEG = b"\xff\xd8"
# JPEG's markers that hold a size (the starts of frame), and those a length follows.
_JPEG_FRAMES = (frozenset(range(0xC0, 0xD0)) | {0xDE}) - {0xC4, 0xC8, 0xCC}
_JPEG_SEGMENTS = (frozenset(range(0xC0, 0xF0)) | {0xFE}) - {0xC8, *range(0xD0, 0xDA)}
# The image processors' own limit on how long and thin an image may be.
_MAX_ASPECT_RATIO = 200


def image_chunk(image: Any, base_model: str) -> ImageChunk:
    """`image` as `base_model` reads it: a PNG or JPEG file's bytes or path, or a
    Pillow image (sent as PNG)."""
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            data = f.read()
    elif hasattr(image, "save"):
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        data = buffer.getvalue()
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


@lru_cache(maxsize=8)
def _settings(base_model: str) -> Dict[str, int]:
    """The model's image settings, from its Hugging Face repo."""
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
    return {
        "unit": config["patch_size"] * config["merge_size"],
        "min_pixels": config["size"]["shortest_edge"],
        "max_pixels": config["size"]["longest_edge"],
    }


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
