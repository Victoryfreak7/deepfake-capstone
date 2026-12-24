from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

from backend.app.api.deps import get_storage
from backend.app.core.config import Settings, get_settings
from backend.app.core.storage import LocalDiskStorage, StorageProtocol

router = APIRouter(tags=["local-dev-storage"])

_VIDEO_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def _require_local_dev_storage(
    settings: Settings = Depends(get_settings),
    storage: StorageProtocol = Depends(get_storage),
) -> LocalDiskStorage:
    if settings.environment != "local_dev" or not isinstance(storage, LocalDiskStorage):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    return storage


@router.post("/dev-upload/{key:path}", status_code=status.HTTP_204_NO_CONTENT, include_in_schema=False)
async def dev_upload_object(
    key: str,
    request: Request,
    storage: LocalDiskStorage = Depends(_require_local_dev_storage),
) -> Response:
    form = await request.form()
    form_key = form.get("key")
    content_type = form.get("Content-Type")
    max_bytes_raw = form.get("max_bytes")
    expires_raw = form.get("expires")
    signature = form.get("signature")
    uploaded = form.get("file")

    if (
        not isinstance(form_key, str)
        or not isinstance(content_type, str)
        or not isinstance(max_bytes_raw, str)
        or not isinstance(expires_raw, str)
        or not isinstance(signature, str)
        or not isinstance(uploaded, UploadFile)
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid multipart upload payload.")

    if form_key != key:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Upload key mismatch.")

    try:
        max_bytes = int(max_bytes_raw)
        expires = int(expires_raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload signature metadata.") from exc

    if not storage.verify_presigned_post(
        key=key,
        content_type=content_type,
        max_bytes=max_bytes,
        expires=expires,
        signature=signature,
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid or expired upload signature.")

    buf = bytearray()
    chunk_size = 65536
    while True:
        chunk = await uploaded.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Uploaded file exceeds presigned size limit.",
            )

    if len(buf) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    try:
        storage.put_bytes(key, bytes(buf))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/dev-files/{key:path}", include_in_schema=False)
def dev_get_object(
    key: str,
    request: Request,
    storage: LocalDiskStorage = Depends(_require_local_dev_storage),
) -> FileResponse:
    expires_raw = request.query_params.get("expires")
    signature = request.query_params.get("signature")
    if not expires_raw or not signature:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Missing signature parameters.")

    try:
        expires = int(expires_raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid expiry parameter.") from exc

    if not storage.verify_presigned_get(key=key, expires=expires, signature=signature):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid or expired playback signature.")

    try:
        file_path = storage.resolve_existing_file(key)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Object not found.") from exc

    suffix = Path(key).suffix.lower()
    media_type = _VIDEO_MIME_BY_EXT.get(suffix) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    return FileResponse(path=file_path, media_type=media_type)
