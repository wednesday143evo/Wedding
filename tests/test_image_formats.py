from __future__ import annotations

import io

import pytest
from PIL import Image

from backend.app import guest
from backend.app.image_formats import (
    ImageValidationError,
    register_heif_support,
    validate_image_bytes,
    validate_image_file,
)


def _image_bytes(image_format: str) -> bytes:
    if image_format == "HEIF":
        register_heif_support()
    output = io.BytesIO()
    Image.new("RGB", (8, 8), color=(120, 80, 40)).save(output, format=image_format)
    return output.getvalue()


@pytest.mark.parametrize(
    ("filename", "mime_type", "image_format", "expected_mime"),
    [
        ("photo.jpg", "image/jpeg", "JPEG", "image/jpeg"),
        ("photo.png", "image/png", "PNG", "image/png"),
        ("photo.webp", "image/webp", "WEBP", "image/webp"),
    ],
)
def test_validate_supported_raster_images(
    filename: str,
    mime_type: str,
    image_format: str,
    expected_mime: str,
) -> None:
    assert (
        validate_image_bytes(_image_bytes(image_format), filename, mime_type)
        == expected_mime
    )


def test_validate_heic_and_heif_images() -> None:
    heif_bytes = _image_bytes("HEIF")

    assert validate_image_bytes(heif_bytes, "photo.heic", "image/heic") == "image/heic"
    assert validate_image_bytes(heif_bytes, "photo.heif", "image/heif") == "image/heif"


def test_selfie_validator_accepts_heic(tmp_path) -> None:
    image_path = tmp_path / "selfie.image"
    image_path.write_bytes(_image_bytes("HEIF"))

    guest._validate_selfie(image_path, "selfie.heic", "image/heic")


def test_validate_image_file_checks_drive_mime_and_contents(tmp_path) -> None:
    image_path = tmp_path / "photo.image"
    image_path.write_bytes(_image_bytes("JPEG"))

    assert validate_image_file(image_path, "photo.jpg", "image/jpeg") == "image/jpeg"
    with pytest.raises(ImageValidationError):
        validate_image_file(image_path, "photo.jpg", "image/png")


@pytest.mark.parametrize(
    ("filename", "mime_type", "image_bytes"),
    [
        ("photo.jpg", "image/png", _image_bytes("JPEG")),
        ("photo.png", "image/png", _image_bytes("JPEG")),
        ("photo.svg", "image/svg+xml", b"<svg></svg>"),
        ("photo.jpg", "image/jpeg", b"MZ executable"),
    ],
)
def test_reject_unsupported_or_mismatched_images(
    filename: str,
    mime_type: str,
    image_bytes: bytes,
) -> None:
    with pytest.raises(ImageValidationError):
        validate_image_bytes(image_bytes, filename, mime_type)


def test_infer_mime_for_browser_files_without_a_reported_type() -> None:
    assert (
        validate_image_bytes(_image_bytes("JPEG"), "photo.jpg", "application/octet-stream")
        == "image/jpeg"
    )
