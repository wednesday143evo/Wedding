from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.app.image_formats import ImageValidationError, validate_image_bytes

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/gallery", tags=["gallery-upload"])

DEFAULT_APPS_SCRIPT_URL = (
    "https://script.google.com/macros/s/"
    "AKfycby8de-EqkoWKOGJqxsr5kKfkKtIiGOTEUx4VbfOkxloE7Mdam_LZ2EoJzdf6oRm92s/exec"
)
MAX_GALLERY_IMAGE_BYTES = 10 * 1024 * 1024
MAX_UPSTREAM_RESPONSE_BYTES = 64 * 1024


class GalleryUploadRequest(BaseModel):
    filename: str = Field(max_length=255)
    mime_type: str = Field(alias="mimeType", max_length=100)
    base64_data: str = Field(alias="base64")


def _validate_upload(payload: GalleryUploadRequest) -> dict[str, str]:
    filename = payload.filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    mime_type = payload.mime_type.strip().lower()
    encoded = payload.base64_data
    if (
        not filename
        or filename in {".", ".."}
        or any(ord(character) < 32 or ord(character) == 127 for character in filename)
    ):
        raise HTTPException(status_code=422, detail="Choose a valid photo filename.")
    if len(encoded) > ((MAX_GALLERY_IMAGE_BYTES + 2) // 3) * 4:
        raise HTTPException(status_code=413, detail="Photos must be 10 MB or smaller.")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="The selected photo could not be decoded.") from None
    if not image_bytes:
        raise HTTPException(status_code=422, detail="Choose a photo to upload.")
    if len(image_bytes) > MAX_GALLERY_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Photos must be 10 MB or smaller.")
    try:
        mime_type = validate_image_bytes(image_bytes, filename, mime_type)
    except ImageValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "filename": filename,
        "mimeType": mime_type,
        "base64": encoded,
    }


def _configured_script_url() -> str:
    url = os.getenv("WPF_APPS_SCRIPT_WEB_APP_URL", "").strip() or DEFAULT_APPS_SCRIPT_URL
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "script.google.com"
        or re.fullmatch(r"/macros/s/[A-Za-z0-9_-]+/exec", parsed.path) is None
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(
            status_code=500,
            detail="WPF_APPS_SCRIPT_WEB_APP_URL must be a Google Apps Script web app URL.",
        )
    return url


def _forward_upload(payload: dict[str, str]) -> dict[str, str]:
    request = Request(
        _configured_script_url(),
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            response_body = response.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
    except HTTPError as error:
        logger.warning("Apps Script photo upload failed with HTTP %s", error.code)
        raise HTTPException(
            status_code=502,
            detail="The wedding gallery rejected the photo upload.",
        ) from None
    except (TimeoutError, URLError, OSError):
        logger.exception("Could not reach the Apps Script photo upload service")
        raise HTTPException(
            status_code=502,
            detail="The wedding gallery upload service is unavailable.",
        ) from None
    if len(response_body) > MAX_UPSTREAM_RESPONSE_BYTES:
        raise HTTPException(
            status_code=502,
            detail="The wedding gallery returned an invalid upload response.",
        )
    try:
        result: Any = json.loads(response_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(
            status_code=502,
            detail="The wedding gallery returned an invalid upload response.",
        ) from None
    if not isinstance(result, dict) or result.get("status") != "success":
        raise HTTPException(
            status_code=502,
            detail="The wedding gallery did not confirm the photo upload.",
        )
    return {"status": "success"}


@router.post("/upload")
async def upload_gallery_photo(payload: GalleryUploadRequest) -> dict[str, str]:
    validated_payload = _validate_upload(payload)
    return await run_in_threadpool(_forward_upload, validated_payload)
