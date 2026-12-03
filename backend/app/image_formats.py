from __future__ import annotations

from io import BytesIO
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

MAX_IMAGE_PIXELS = 50_000_000

_FORMAT_FAMILIES = {
    "JPEG": "jpeg",
    "PNG": "png",
    "WEBP": "webp",
    "HEIF": "heif",
    "HEIC": "heif",
}
_MIME_FAMILIES = {
    "image/jpeg": "jpeg",
    "image/png": "png",
    "image/webp": "webp",
    "image/heic": "heif",
    "image/heif": "heif",
}
_EXTENSION_FAMILIES = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".webp": "webp",
    ".heic": "heif",
    ".heif": "heif",
}

SUPPORTED_IMAGE_MIME_TYPES = frozenset(_MIME_FAMILIES)
SUPPORTED_PIL_FORMATS = frozenset(_FORMAT_FAMILIES)


class ImageValidationError(ValueError):
    """An uploaded file is not a supported, valid raster image."""


def register_heif_support() -> None:
    try:
        from pillow_heif import register_heif_opener
    except ImportError as error:
        raise ImageValidationError(
            "HEIC/HEIF support is unavailable. Install the backend AI requirements."
        ) from error
    register_heif_opener()


def _families_for_upload(filename: str, mime_type: str | None) -> tuple[str, str]:
    safe_name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    extension = PurePosixPath(safe_name).suffix.lower()
    extension_family = _EXTENSION_FAMILIES.get(extension)
    if not extension_family:
        raise ImageValidationError("Choose a JPEG, PNG, WebP or HEIC/HEIF image.")

    declared_mime = (mime_type or "").split(";", 1)[0].strip().lower()
    declared_family = _MIME_FAMILIES.get(declared_mime)
    if (
        declared_mime
        and declared_mime != "application/octet-stream"
        and not declared_family
    ):
        raise ImageValidationError("Choose a JPEG, PNG, WebP or HEIC/HEIF image.")
    if declared_family and declared_family != extension_family:
        raise ImageValidationError("The photo extension does not match its MIME type.")
    return extension_family, extension


def _validate_open_image(image: Any, extension_family: str, extension: str) -> str:
    actual_family = _FORMAT_FAMILIES.get((image.format or "").upper())
    if actual_family != extension_family:
        raise ImageValidationError("The photo contents do not match its file type.")
    width, height = image.size
    if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
        raise ImageValidationError("Image dimensions exceed the safe 50-megapixel limit.")
    image.verify()
    if extension_family == "heif":
        return "image/heic" if extension == ".heic" else "image/heif"
    return {
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
    }[extension_family]


def validate_image_bytes(
    image_bytes: bytes,
    filename: str,
    mime_type: str | None,
) -> str:
    from PIL import Image, UnidentifiedImageError

    extension_family, extension = _families_for_upload(filename, mime_type)

    register_heif_support()
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return _validate_open_image(image, extension_family, extension)
    except ImageValidationError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:
        raise ImageValidationError("Choose a valid, decodable image file.") from error


def validate_image_file(path: Path, filename: str, mime_type: str | None) -> str:
    from PIL import Image, UnidentifiedImageError

    extension_family, extension = _families_for_upload(filename, mime_type)
    register_heif_support()
    try:
        with Image.open(path) as image:
            return _validate_open_image(image, extension_family, extension)
    except ImageValidationError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:
        raise ImageValidationError("Choose a valid, decodable image file.") from error
