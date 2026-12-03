from __future__ import annotations

import logging
import os
import re
from typing import Any, Iterator
from urllib.parse import quote

from googleapiclient.discovery import Resource, build
from googleapiclient.errors import HttpError

from backend.app.image_formats import SUPPORTED_IMAGE_MIME_TYPES

logger = logging.getLogger(__name__)

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
MAX_DRIVE_PAGE_SIZE = 1000


def public_drive_configured() -> bool:
    return bool(
        os.getenv("GOOGLE_API_KEY", "").strip()
        and os.getenv("GOOGLE_DRIVE_FOLDER_ID", "").strip()
    )


def _configured_folder_id() -> str:
    folder_id = os.getenv("GOOGLE_DRIVE_FOLDER_ID", "").strip()
    if not folder_id:
        raise RuntimeError("Set GOOGLE_DRIVE_FOLDER_ID in .env before indexing photos.")
    if re.fullmatch(r"[A-Za-z0-9_-]+", folder_id) is None:
        raise RuntimeError("GOOGLE_DRIVE_FOLDER_ID contains unsupported characters.")
    return folder_id


def _drive_service() -> Resource:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY in .env before indexing photos.")
    try:
        return build("drive", "v3", developerKey=api_key, cache_discovery=False)
    except Exception:
        raise RuntimeError("Could not initialize the Google Drive API client.") from None


def _execute(request: Any) -> dict[str, Any]:
    try:
        return request.execute(num_retries=3)
    except HttpError as error:
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(getattr(error, "resp", None), "status", "unknown")
        raise RuntimeError(f"Google Drive API request failed (HTTP {status}).") from None


def _escape_query_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _folder_metadata(service: Resource, folder_id: str) -> dict[str, Any]:
    result = _execute(
        service.files().get(
            fileId=folder_id,
            fields="id,name,mimeType",
            supportsAllDrives=True,
        )
    )
    if result.get("mimeType") != FOLDER_MIME_TYPE:
        raise RuntimeError("GOOGLE_DRIVE_FOLDER_ID must identify a Google Drive folder.")
    return result


def _iter_images(
    service: Resource,
    root_folder_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    folder_id = root_folder_id or _configured_folder_id()
    root = _folder_metadata(service, folder_id)
    pending: list[tuple[str, str]] = [(folder_id, str(root["name"]))]
    visited: set[str] = set()

    while pending:
        parent_id, parent_path = pending.pop()
        if parent_id in visited:
            continue
        visited.add(parent_id)
        page_token: str | None = None
        while True:
            parameters: dict[str, Any] = {
                "q": f"'{_escape_query_value(parent_id)}' in parents and trashed = false",
                "pageSize": MAX_DRIVE_PAGE_SIZE,
                "fields": (
                    "nextPageToken,files(id,name,mimeType,size,modifiedTime,md5Checksum,"
                    "imageMediaMetadata(width,height,time))"
                ),
                "supportsAllDrives": True,
                "includeItemsFromAllDrives": True,
            }
            if page_token:
                parameters["pageToken"] = page_token
            listing = _execute(service.files().list(**parameters))
            for entry in listing.get("files", []):
                mime_type = str(entry.get("mimeType", ""))
                if mime_type == FOLDER_MIME_TYPE:
                    pending.append((str(entry["id"]), f"{parent_path}/{entry['name']}"))
                elif mime_type in SUPPORTED_IMAGE_MIME_TYPES:
                    entry["relative_path"] = f"{parent_path}/{entry['name']}"
                    yield entry
            page_token = listing.get("nextPageToken")
            if not page_token:
                break


def index_public_folder(
    *,
    force_reindex: bool = False,
    rebuild: bool = False,
) -> dict[str, int]:
    """Index all public images in the configured folder and its subfolders."""
    service = _drive_service()
    folder_id = _configured_folder_id()
    folder = _folder_metadata(service, folder_id)

    from backend.app.vision import (
        VisionUnavailable,
        clear_face_index,
        expire_face_embeddings,
        get_engine,
        process_drive_photo,
    )

    expire_face_embeddings()
    get_engine()
    totals = {
        "discovered": 0,
        "processed": 0,
        "unchanged": 0,
        "duplicates": 0,
        "faces": 0,
        "errors": 0,
    }

    logger.info("Indexing public Google Drive folder %s", folder["name"])
    try:
        images = (
            list(_iter_images(service, folder_id))
            if rebuild
            else _iter_images(service, folder_id)
        )
        if rebuild:
            removed = clear_face_index()
            logger.info("Cleared %s old photo records before rebuilding the index", removed)
        for item in images:
            totals["discovered"] += 1
            try:
                result = process_drive_photo(
                    service,
                    item,
                    force_reindex=force_reindex or rebuild,
                )
            except VisionUnavailable:
                raise
            except Exception:
                logger.exception("Could not index Drive photo %s", item.get("name", item.get("id")))
                totals["errors"] += 1
                continue

            status = result.get("status")
            if status == "unchanged":
                totals["unchanged"] += 1
            else:
                totals["processed"] += 1
            if status == "duplicate":
                totals["duplicates"] += 1
            if status == "error":
                totals["errors"] += 1
                logger.error(
                    "Indexing failed for %s: %s",
                    item.get("name", item.get("id")),
                    result.get("error", "unknown error"),
                )
            totals["faces"] += int(result.get("faces", 0))
            if totals["discovered"] % 25 == 0:
                logger.info(
                    "Scanned %s photos (%s faces)",
                    totals["discovered"],
                    totals["faces"],
                )
    except RuntimeError as error:
        logger.error("%s", error)
        raise

    logger.info(
        "Drive indexing complete: %s discovered, %s processed, %s unchanged, "
        "%s duplicates, %s faces, %s errors",
        totals["discovered"],
        totals["processed"],
        totals["unchanged"],
        totals["duplicates"],
        totals["faces"],
        totals["errors"],
    )
    return totals


def photo_preview_url(file_id: str) -> str:
    return (
        f"https://drive.google.com/thumbnail?id={quote(file_id, safe='')}"
        "&sz=w1200"
    )


def photo_download_url(file_id: str) -> str:
    return f"https://drive.google.com/uc?export=download&id={quote(file_id, safe='')}"
