"""Validated, metadata-free images stored in the existing RustFS S3 service."""

import asyncio
import hashlib
import io
import warnings
from dataclasses import dataclass
from uuid import uuid4

import boto3
from botocore.config import Config
from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass(frozen=True)
class ValidImage:
    data: bytes
    content_type: str
    width: int
    height: int


def validate_image(data, content_type, settings):
    if len(data) > settings.image_max_bytes:
        raise ValueError("Image exceeds size limit")
    formats = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
    if content_type not in formats:
        raise ValueError("Allowed image formats: PNG, JPEG, WebP")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format != formats[content_type]:
                    raise ValueError("Image content does not match Content-Type")
                if image.width * image.height > settings.image_max_pixels:
                    raise ValueError("Image exceeds pixel limit")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Animated images are not supported")
                image.load()
                # Bound vision input; strip EXIF, filenames and other metadata.
                oriented = ImageOps.exif_transpose(image)
                oriented.thumbnail((1024, 1024))
                rgba = oriented.convert("RGBA")
                pixels = Image.new("RGB", rgba.size, "white")
                pixels.paste(rgba, mask=rgba.getchannel("A"))
                output = io.BytesIO()
                pixels.save(output, format="PNG")
                result = output.getvalue()
                if len(result) > settings.image_max_bytes:
                    raise ValueError("Normalized image exceeds size limit")
                return ValidImage(result, "image/png", pixels.width, pixels.height)
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ValueError("Invalid or unsafe image") from error


class S3ImageStore:
    def __init__(self, settings):
        self.settings = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=self.settings.s3_endpoint_url,
                aws_access_key_id=self.settings.s3_access_key.get_secret_value(),
                aws_secret_access_key=self.settings.s3_secret_key.get_secret_value(),
                region_name="us-east-1",
                config=Config(
                    connect_timeout=3,
                    read_timeout=10,
                    retries={"total_max_attempts": 1},
                    s3={"addressing_style": "path"},
                ),
            )
        return self._client

    async def put(self, image):
        image_id = str(uuid4())
        key = f"images/{image_id}.png"
        await asyncio.to_thread(
            self.client.put_object,
            Bucket=self.settings.image_bucket,
            Key=key,
            Body=image.data,
            ContentType=image.content_type,
        )
        return {
            "image_id": image_id,
            "object_key": key,
            "content_type": image.content_type,
            "size_bytes": len(image.data),
            "width": image.width,
            "height": image.height,
            "sha256": hashlib.sha256(image.data).hexdigest(),
        }

    async def get(self, metadata):
        def read():
            result = self.client.get_object(
                Bucket=self.settings.image_bucket, Key=metadata["object_key"]
            )
            try:
                data = result["Body"].read(self.settings.image_max_bytes + 1)
            finally:
                result["Body"].close()
            if (
                len(data) != metadata["size_bytes"]
                or hashlib.sha256(data).hexdigest() != metadata["sha256"]
            ):
                raise ValueError("Stored image integrity check failed")
            return data

        return await asyncio.to_thread(read)

    async def delete(self, metadata):
        await asyncio.to_thread(
            self.client.delete_object, Bucket=self.settings.image_bucket, Key=metadata["object_key"]
        )
