from __future__ import annotations

import hashlib
import hmac
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Protocol
from urllib.parse import quote, urlencode, urlparse, urlunparse

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from backend.app.core.config import Settings


class StorageProtocol(Protocol):
    def ensure_bucket_exists(self, cors_origins: List[str]) -> None: ...
    def create_presigned_post(self, key: str, max_bytes: int, content_type: str, expires_in: int = 300) -> Dict[str, Any]: ...
    def create_presigned_get(self, key: str, expires_in: int = 300) -> str: ...
    def download_file(self, key: str, destination: Path) -> None: ...
    def object_exists(self, key: str) -> bool: ...
    def delete_object(self, key: str) -> None: ...
    def delete_prefix(self, prefix: str) -> int: ...


def _rewrite_public_url(url: str, public_endpoint: str) -> str:
    if not public_endpoint:
        return url
    parsed_src = urlparse(url)
    parsed_pub = urlparse(public_endpoint)
    return urlunparse(
        (
            parsed_pub.scheme or parsed_src.scheme,
            parsed_pub.netloc or parsed_src.netloc,
            parsed_src.path,
            parsed_src.params,
            parsed_src.query,
            parsed_src.fragment,
        )
    )


class S3Storage:
    """Private S3 / MinIO storage adapter enforcing no public access and size-bounded presigned POSTs."""

    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket
        self.region = settings.s3_region
        self.public_endpoint = settings.s3_public_endpoint_url
        cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=cfg,
        )
        self.public_client = boto3.client(
            "s3",
            endpoint_url=settings.s3_public_endpoint_url or settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=cfg,
        )

    def ensure_bucket_exists(self, cors_origins: List[str]) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            create_kwargs: Dict[str, Any] = {"Bucket": self.bucket}
            if self.region and self.region != "us-east-1":
                create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
            try:
                self.client.create_bucket(**create_kwargs)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
                    raise

        if cors_origins:
            try:
                self.client.put_bucket_cors(
                    Bucket=self.bucket,
                    CORSConfiguration={
                        "CORSRules": [
                            {
                                "AllowedHeaders": ["*"],
                                "AllowedMethods": ["GET", "POST", "PUT", "HEAD"],
                                "AllowedOrigins": cors_origins,
                                "ExposeHeaders": ["ETag"],
                                "MaxAgeSeconds": 300,
                            }
                        ]
                    },
                )
            except ClientError:
                pass

    def create_presigned_post(
        self,
        key: str,
        max_bytes: int,
        content_type: str,
        expires_in: int = 300,
    ) -> Dict[str, Any]:
        presigned = self.public_client.generate_presigned_post(
            Bucket=self.bucket,
            Key=key,
            Fields={"Content-Type": content_type},
            Conditions=[
                {"Content-Type": content_type},
                ["content-length-range", 1, max_bytes],
            ],
            ExpiresIn=expires_in,
        )
        presigned["url"] = _rewrite_public_url(presigned["url"], self.public_endpoint)
        return presigned

    def create_presigned_get(self, key: str, expires_in: int = 300) -> str:
        url = self.public_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )
        return _rewrite_public_url(url, self.public_endpoint)

    def download_file(self, key: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(destination))

    def object_exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def delete_object(self, key: str) -> None:
        if not key:
            return
        try:
            self.client.delete_object(Bucket=self.bucket, Key=key)
        except ClientError:
            pass

    def delete_prefix(self, prefix: str) -> int:
        if not prefix:
            return 0
        deleted = 0
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                objs = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
                if objs:
                    self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": objs})
                    deleted += len(objs)
        except ClientError:
            pass
        return deleted


class LocalDiskStorage:
    """
    Local filesystem storage adapter for explicit `environment == 'local_dev'` runs.
    Issues HMAC-signed upload/playback URLs served by `/v1/dev-upload/*` and `/v1/dev-files/*`.
    """

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.local_storage_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base_url = settings.local_api_base_url.rstrip("/")
        self.signing_secret = settings.jwt_secret_key.encode("utf-8")
        self.max_upload_bytes = settings.max_upload_bytes

    def _sign(self, message: str) -> str:
        return hmac.new(self.signing_secret, message.encode("utf-8"), hashlib.sha256).hexdigest()

    def _resolve_key(self, key: str) -> Path:
        if not key or key.startswith("/") or "\\" in key or "\x00" in key:
            raise ValueError("Invalid storage key.")
        parts = Path(key).parts
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("Invalid storage key.")
        candidate = (self.root / key).resolve()
        if candidate == self.root or not candidate.is_relative_to(self.root):
            raise ValueError("Storage key escapes root directory.")
        return candidate

    def ensure_bucket_exists(self, cors_origins: List[str]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, key: str, data: bytes) -> None:
        target = self._resolve_key(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def create_presigned_post(
        self,
        key: str,
        max_bytes: int,
        content_type: str,
        expires_in: int = 300,
    ) -> Dict[str, Any]:
        self._resolve_key(key)
        expires = int(time.time()) + max(1, int(expires_in))
        signature = self._sign(f"post:{key}:{max_bytes}:{content_type}:{expires}")
        encoded_key = quote(key, safe="/")
        return {
            "url": f"{self.base_url}/v1/dev-upload/{encoded_key}",
            "fields": {
                "key": key,
                "Content-Type": content_type,
                "max_bytes": str(max_bytes),
                "expires": str(expires),
                "signature": signature,
            },
        }

    def verify_presigned_post(
        self,
        key: str,
        content_type: str,
        max_bytes: int,
        expires: int,
        signature: str,
    ) -> bool:
        if max_bytes <= 0 or max_bytes > self.max_upload_bytes:
            return False
        if int(time.time()) > expires:
            return False
        expected = self._sign(f"post:{key}:{max_bytes}:{content_type}:{expires}")
        return hmac.compare_digest(signature, expected)

    def create_presigned_get(self, key: str, expires_in: int = 300) -> str:
        self._resolve_key(key)
        expires = int(time.time()) + max(1, int(expires_in))
        signature = self._sign(f"get:{key}:{expires}")
        encoded_key = quote(key, safe="/")
        qs = urlencode({"expires": expires, "signature": signature})
        return f"{self.base_url}/v1/dev-files/{encoded_key}?{qs}"

    def verify_presigned_get(self, key: str, expires: int, signature: str) -> bool:
        if int(time.time()) > expires:
            return False
        expected = self._sign(f"get:{key}:{expires}")
        return hmac.compare_digest(signature, expected)

    def resolve_existing_file(self, key: str) -> Path:
        target = self._resolve_key(key)
        if not target.is_file():
            raise FileNotFoundError(f"Object not found: {key}")
        return target

    def download_file(self, key: str, destination: Path) -> None:
        src = self.resolve_existing_file(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, destination)

    def object_exists(self, key: str) -> bool:
        try:
            target = self._resolve_key(key)
        except ValueError:
            return False
        return target.is_file()

    def _prune_empty_parents(self, directory: Path) -> None:
        current = directory
        while current != self.root and current.is_relative_to(self.root):
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent

    def delete_object(self, key: str) -> None:
        if not key:
            return
        try:
            target = self._resolve_key(key)
        except ValueError:
            return
        if target.is_file():
            target.unlink()
            self._prune_empty_parents(target.parent)

    def delete_prefix(self, prefix: str) -> int:
        if not prefix or prefix.startswith("/") or "\\" in prefix or "\x00" in prefix:
            return 0
        normalized = prefix.lstrip("./")
        if ".." in Path(normalized).parts:
            return 0

        deleted = 0
        for file_path in list(self.root.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(self.root).as_posix()
            if rel.startswith(normalized):
                file_path.unlink()
                self._prune_empty_parents(file_path.parent)
                deleted += 1
        return deleted


class VercelBlobStorage:
    """
    Private Vercel Blob adapter (uses `vercel.blob.sync` + BLOB_READ_WRITE_TOKEN/OIDC).
    Browser uploads and playback use short-lived signed URLs issued by `/api/blob-*-url`.
    """

    def __init__(self, settings: Settings) -> None:
        self.token = settings.blob_read_write_token
        if self.token:
            import os

            os.environ.setdefault("BLOB_READ_WRITE_TOKEN", self.token)

    def ensure_bucket_exists(self, cors_origins: List[str]) -> None:
        return None

    def create_presigned_post(
        self,
        key: str,
        max_bytes: int,
        content_type: str,
        expires_in: int = 300,
    ) -> Dict[str, Any]:
        return {
            "url": "/api/blob-upload-url",
            "fields": {
                "provider": "vercel_blob",
                "key": key,
                "Content-Type": content_type,
                "max_bytes": str(max_bytes),
                "expires_in": str(expires_in),
            },
        }

    def create_presigned_get(self, key: str, expires_in: int = 300) -> str:
        return f"/api/blob-video-url?key={quote(key, safe='')}"

    def download_file(self, key: str, destination: Path) -> None:
        from vercel.blob import sync as blob_sync

        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(destination.suffix + ".tmp")
        try:
            with blob_sync.stream_blob(key, access="private") as dl, tmp.open("wb") as out:
                for chunk in dl:
                    out.write(chunk)
            tmp.replace(destination)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise

    def object_exists(self, key: str) -> bool:
        from vercel.blob import sync as blob_sync

        try:
            blob_sync.head_blob(key)
            return True
        except blob_sync.BlobNotFoundError:
            return False

    def delete_object(self, key: str) -> None:
        if not key:
            return
        from vercel.blob import sync as blob_sync

        try:
            blob_sync.delete_blob(key)
        except blob_sync.BlobNotFoundError:
            pass

    def delete_prefix(self, prefix: str) -> int:
        if not prefix:
            return 0
        from vercel.blob import sync as blob_sync

        paths = [item.pathname for item in blob_sync.query_blobs(prefix=prefix)]
        if not paths:
            return 0
        blob_sync.delete_blob(paths)
        return len(paths)


def get_storage_backend(settings: Settings) -> StorageProtocol:
    """Select VercelBlobStorage, LocalDiskStorage, or S3Storage."""
    backend = (settings.storage_backend or "").strip().lower()
    if backend == "vercel_blob":
        return VercelBlobStorage(settings)
    if backend == "local_dev" or settings.environment == "local_dev":
        return LocalDiskStorage(settings)
    return S3Storage(settings)
