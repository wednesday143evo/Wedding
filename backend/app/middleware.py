from __future__ import annotations

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_SELFIE_REQUEST_BODY_BYTES = 10 * 1024 * 1024 + 256 * 1024
MAX_GALLERY_UPLOAD_REQUEST_BODY_BYTES = 14 * 1024 * 1024
BODY_LIMITS = {
    ("/api/matches", "POST"): (
        MAX_SELFIE_REQUEST_BODY_BYTES,
        "Selfie request must be 10 MB or smaller, including form data.",
    ),
    ("/api/gallery/upload", "POST"): (
        MAX_GALLERY_UPLOAD_REQUEST_BODY_BYTES,
        "Photo upload requests must be 10 MB or smaller.",
    ),
}


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = BODY_LIMITS.get((scope.get("path", ""), scope.get("method", "")))
        if limit is None:
            await self.app(scope, receive, send)
            return
        max_bytes, detail = limit
        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > max_bytes:
                await self._reject(scope, receive, send, detail)
                return

        received_size = 0

        async def limited_receive() -> Message:
            nonlocal received_size
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=detail,
                    )
            return message

        await self.app(scope, limited_receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send, detail: str) -> None:
        from starlette.responses import JSONResponse

        response = JSONResponse(
            status_code=413,
            content={"detail": detail},
        )
        await response(scope, receive, send)
