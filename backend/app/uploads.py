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
from urllib.request import Request as UrlRequest, urlopen

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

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


def _validate_upload_bytes(
    image_bytes: bytes,
    filename: str,
    mime_type: str,
    encoded_base64: str | None = None,
) -> dict[str, str]:
    """Validate uploaded photo bytes and return the normalized Apps Script payload."""
    safe_name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    normalized_mime = mime_type.split(";", 1)[0].strip().lower()
    if (
        not safe_name
        or len(safe_name) > 255
        or safe_name in {".", ".."}
        or any(ord(character) < 32 or ord(character) == 127 for character in safe_name)
    ):
        raise HTTPException(status_code=422, detail="Choose a valid photo filename.")
    if len(normalized_mime) > 100:
        raise HTTPException(status_code=422, detail="Choose a valid photo MIME type.")
    if not image_bytes:
        raise HTTPException(status_code=422, detail="Choose a photo to upload.")
    if len(image_bytes) > MAX_GALLERY_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Photos must be 10 MB or smaller.")
    try:
        validated_mime = validate_image_bytes(image_bytes, safe_name, normalized_mime)
    except ImageValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    encoded = (
        encoded_base64
        if encoded_base64 is not None
        else base64.b64encode(image_bytes).decode("ascii")
    )
    return {
        "filename": safe_name,
        "mimeType": validated_mime,
        "base64": encoded,
    }


def _validate_upload(payload: GalleryUploadRequest) -> dict[str, str]:
    encoded = payload.base64_data
    if len(encoded) > ((MAX_GALLERY_IMAGE_BYTES + 2) // 3) * 4:
        raise HTTPException(status_code=413, detail="Photos must be 10 MB or smaller.")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="The selected photo could not be decoded.") from None
    return _validate_upload_bytes(
        image_bytes,
        payload.filename,
        payload.mime_type,
        encoded_base64=encoded,
    )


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
    request = UrlRequest(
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


async def _read_multipart_upload(request: Request) -> dict[str, str]:
    """Read and validate a multipart FormData photo upload."""
    form = await request.form()
    try:
        upload = form.get("file")
        if not isinstance(upload, (UploadFile, StarletteUploadFile)):
            raise HTTPException(status_code=422, detail="Choose a photo to upload.")
        chunks: list[bytes] = []
        total = 0
        while chunk := await upload.read(64 * 1024):
            total += len(chunk)
            if total > MAX_GALLERY_IMAGE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Photos must be 10 MB or smaller.",
                )
            chunks.append(chunk)
        image_bytes = b"".join(chunks)
        mime_type = upload.content_type or ""
        if not mime_type or mime_type.strip().lower() == "application/octet-stream":
            declared_mime = form.get("mimeType")
            if isinstance(declared_mime, str) and declared_mime.strip():
                mime_type = declared_mime
        return _validate_upload_bytes(
            image_bytes,
            upload.filename or "",
            mime_type,
        )
    finally:
        await form.close()


@router.post("/upload")
async def upload_gallery_photo(request: Request) -> dict[str, str]:
    """Accept either multipart FormData or JSON base64 wedding gallery uploads."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "multipart/form-data":
        validated_payload = await _read_multipart_upload(request)
    else:
        try:
            raw_payload = await request.json()
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise HTTPException(status_code=422, detail="Invalid JSON upload payload.") from None
        try:
            payload = GalleryUploadRequest.model_validate(raw_payload)
        except ValidationError as error:
            raise RequestValidationError(error.errors()) from None
        validated_payload = _validate_upload(payload)
    return await run_in_threadpool(_forward_upload, validated_payload)
