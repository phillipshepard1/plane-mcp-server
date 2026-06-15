"""Media-attachment tools for Plane MCP Server.

These tools let a (possibly remote) MCP client attach images/videos to a work
item without relying on Plane's native attachment storage. Files are stored in
a Cloudflare R2 bucket and the resulting public URL is attached to the work item
both as an inline image in a comment and as a formal work-item link.

Flow (e.g. from a remote/Cloud client that cannot push raw bytes through a tool
argument):
    1. ``create_media_upload_url`` -> returns a presigned R2 PUT URL + the final
       public URL. The client (e.g. a code sandbox that holds the bytes) PUTs the
       file directly to Cloudflare.
    2. ``attach_media_to_work_item`` -> takes the resulting public URL (or any
       URL) and attaches it to the work item.

R2 configuration is read from environment variables (set in the deployment, not
committed):
    R2_S3_ENDPOINT        e.g. https://<account_id>.r2.cloudflarestorage.com
    R2_BUCKET             bucket name, e.g. plane-attachments
    R2_ACCESS_KEY_ID      S3 API access key id
    R2_SECRET_ACCESS_KEY  S3 API secret access key
    R2_PUBLIC_BASE_URL    public base, e.g. https://pub-<hash>.r2.dev
    R2_KEY_PREFIX         optional object-key prefix (default: "work-items")
"""

import html
import os
import uuid
from typing import Any, Literal

import boto3
from botocore.config import Config
from fastmcp import FastMCP
from plane.models.work_items import (
    CreateWorkItemComment,
    CreateWorkItemLink,
)
from pydantic import BaseModel

from plane_mcp.client import get_plane_client_context

# Extensions we treat as inline-renderable images vs. link-only video.
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".avif"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".m4v", ".avi", ".mkv"}

MediaKind = Literal["image", "video", "file", "auto"]


class MediaUploadTarget(BaseModel):
    """A presigned upload target plus the URL the file will be reachable at."""

    upload_url: str
    public_url: str
    object_key: str
    method: str = "PUT"
    content_type: str | None = None
    expires_in: int
    # Headers the client MUST send on the PUT for the signature to validate.
    required_headers: dict[str, str] = {}


class AttachMediaResult(BaseModel):
    """Result of attaching a media URL to a work item."""

    public_url: str
    media_kind: str
    comment_id: str | None = None
    link_id: str | None = None


def _r2_client() -> Any:
    """Build an S3 client for Cloudflare R2.

    The ``request_checksum_calculation="when_required"`` setting is essential:
    recent botocore otherwise injects ``x-amz-checksum-*`` headers into the
    presigned signature, which R2 rejects with HTTP 403 unless the uploading
    client echoes those headers back.
    """
    endpoint = os.getenv("R2_S3_ENDPOINT")
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    if not (endpoint and access_key and secret_key):
        raise RuntimeError(
            "R2 is not configured: set R2_S3_ENDPOINT, R2_ACCESS_KEY_ID and "
            "R2_SECRET_ACCESS_KEY in the environment."
        )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            signature_version="s3v4",
            region_name="auto",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def _safe_name(file_name: str) -> str:
    """Keep a readable, URL-safe tail for the object key."""
    base = os.path.basename(file_name).strip().replace(" ", "_")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    cleaned = "".join(c for c in base if c in allowed)
    return cleaned or "file"


def _infer_kind(url: str, file_name: str | None) -> MediaKind:
    candidate = (file_name or url).lower()
    # Strip query/fragment before checking the extension.
    candidate = candidate.split("?", 1)[0].split("#", 1)[0]
    ext = os.path.splitext(candidate)[1]
    if ext in _IMAGE_EXTS:
        return "image"
    if ext in _VIDEO_EXTS:
        return "video"
    return "file"


def register_work_item_attachment_tools(mcp: FastMCP) -> None:
    """Register media-attachment tools with the MCP server."""

    @mcp.tool()
    def create_media_upload_url(
        file_name: str,
        content_type: str | None = None,
        expires_in: int = 900,
    ) -> MediaUploadTarget:
        """
        Create a presigned Cloudflare R2 upload URL for a media file.

        Use this when you hold the file bytes locally (e.g. a screenshot in a
        code sandbox) and need to get them onto Plane. PUT the raw bytes to the
        returned ``upload_url`` (sending any ``required_headers``), then call
        ``attach_media_to_work_item`` with the returned ``public_url``.

        Args:
            file_name: Original file name (used for the object key and label)
            content_type: MIME type (e.g. "image/png"). If set, the PUT request
                must send a matching "Content-Type" header.
            expires_in: Seconds the upload URL stays valid (default 900)

        Returns:
            MediaUploadTarget with upload_url, public_url and object_key
        """
        bucket = os.getenv("R2_BUCKET")
        public_base = os.getenv("R2_PUBLIC_BASE_URL")
        if not (bucket and public_base):
            raise RuntimeError(
                "R2 is not configured: set R2_BUCKET and R2_PUBLIC_BASE_URL."
            )
        prefix = os.getenv("R2_KEY_PREFIX", "work-items").strip("/")
        object_key = f"{prefix}/{uuid.uuid4().hex}/{_safe_name(file_name)}"

        params: dict[str, Any] = {"Bucket": bucket, "Key": object_key}
        required_headers: dict[str, str] = {}
        if content_type:
            params["ContentType"] = content_type
            required_headers["Content-Type"] = content_type

        upload_url = _r2_client().generate_presigned_url(
            "put_object", Params=params, ExpiresIn=expires_in
        )
        public_url = f"{public_base.rstrip('/')}/{object_key}"

        return MediaUploadTarget(
            upload_url=upload_url,
            public_url=public_url,
            object_key=object_key,
            content_type=content_type,
            expires_in=expires_in,
            required_headers=required_headers,
        )

    @mcp.tool()
    def attach_media_to_work_item(
        project_id: str,
        work_item_id: str,
        url: str,
        file_name: str | None = None,
        media_kind: MediaKind = "auto",
        title: str | None = None,
        access: str | None = None,
    ) -> AttachMediaResult:
        """
        Attach a media URL to a work item.

        Adds the URL to the work item in two ways: (1) a comment that renders the
        image inline (images) or links to it (video/other), and (2) a formal
        work-item link entry. The URL can be one returned by
        ``create_media_upload_url`` or any other publicly reachable URL.

        Args:
            project_id: UUID of the project
            work_item_id: UUID of the work item
            url: Publicly reachable URL of the media
            file_name: Original file name, used as the label
            media_kind: "image", "video", "file", or "auto" (infer from URL/name)
            title: Optional heading shown above the media in the comment
            access: Comment access level ("INTERNAL" or "EXTERNAL")

        Returns:
            AttachMediaResult with the created comment_id and link_id
        """
        client, workspace_slug = get_plane_client_context()

        kind: MediaKind = (
            _infer_kind(url, file_name) if media_kind == "auto" else media_kind
        )

        label = html.escape(title or file_name or "Attachment")
        safe_url = html.escape(url, quote=True)
        link_text = html.escape(file_name or url)

        if kind == "image":
            comment_html = (
                f'<p>{label}</p>'
                f'<p><img src="{safe_url}" alt="{label}" /></p>'
                f'<p><a href="{safe_url}" target="_blank">{link_text}</a></p>'
            )
        else:
            # Video and other files: Plane's editor does not reliably render a
            # <video> tag, so link it instead.
            comment_html = (
                f'<p>{label}</p>'
                f'<p><a href="{safe_url}" target="_blank">{link_text}</a></p>'
            )

        from typing import get_args

        from plane.models.enums import AccessEnum

        validated_access = access if access in get_args(AccessEnum) else None

        comment = client.work_items.comments.create(
            workspace_slug=workspace_slug,
            project_id=project_id,
            work_item_id=work_item_id,
            data=CreateWorkItemComment(
                comment_html=comment_html,
                access=validated_access,  # type: ignore[arg-type]
            ),
        )

        link = client.work_items.links.create(
            workspace_slug=workspace_slug,
            project_id=project_id,
            work_item_id=work_item_id,
            data=CreateWorkItemLink(url=url),
        )

        return AttachMediaResult(
            public_url=url,
            media_kind=kind,
            comment_id=str(getattr(comment, "id", None)) if comment else None,
            link_id=str(getattr(link, "id", None)) if link else None,
        )
