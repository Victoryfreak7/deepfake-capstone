from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Protocol
from urllib.parse import urlparse, urlunparse

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from backend.app.core.config import Settings


class StorageProtocol(Protocol):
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
            self.client.create_bucket(Bucket=self.bucket)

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
