"""Reject oversized uploads from Content-Length before multipart parsing spools them."""
import json

from app.config.settings import settings

# Multipart boundaries and part headers add a little on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


class UploadLimitMiddleware:
    def __init__(self, app, path_suffix: str = "/video/upload"):
        self.app = app
        self.path_suffix = path_suffix

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"].endswith(self.path_suffix):
            headers = dict(scope.get("headers") or [])
            try:
                length = int(headers.get(b"content-length", b"0"))
            except ValueError:
                length = 0
            limit = int(settings.MAX_UPLOAD_MB) * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES
            if length > limit:
                body = json.dumps({"detail": f"Video exceeds the {settings.MAX_UPLOAD_MB} MB upload limit"}).encode()
                await send({
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
                })
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
