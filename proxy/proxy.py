"""OpenAI-compatible image input budget adapter. Engine stays on loopback."""

import asyncio
import base64
import binascii
import io
import ipaddress
import json
import math
import os
import socket

from aiohttp import (
    ClientError,
    ClientSession,
    ClientTimeout,
    DummyCookieJar,
    TCPConnector,
    web,
)
from aiohttp.resolver import ThreadedResolver
from budget import fit_to_size, plan_sizes
from multidict import CIMultiDict
from PIL import Image, ImageOps, UnidentifiedImageError
from yarl import URL

MAX_BODY = 32 * 1024**2
MAX_BYTES = 32 * 1024**2
MAX_PIXELS = 48_000_000
MAX_IMAGES = 4
FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
}


class InputError(Exception):
    def __init__(self, message, status=400):
        self.status = status
        super().__init__(message)


def public_address(host):
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if getattr(ip, "sixtofour", None) or getattr(ip, "teredo", None):
        return False
    return ip.is_global and not (
        ip.is_multicast or ip.is_reserved or ip.is_link_local or ip.is_loopback
    )


class PublicResolver(ThreadedResolver):
    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        addresses = await super().resolve(host, port, family)
        if not addresses or any(
            not public_address(entry["host"]) for entry in addresses
        ):
            raise InputError("Image URL must resolve to public IP addresses.")
        return addresses


def public_url(url, allowed):
    host = url.raw_host or ""
    if (
        url.scheme not in {"http", "https"}
        or not host
        or url.user is not None
        or url.password is not None
    ):
        raise InputError("Use a public HTTP(S) image URL or a base64 image data URL.")
    if "%" in host or (
        (":" in host or host.replace(".", "").isdigit()) and not public_address(host)
    ):
        raise InputError("Private or ambiguous image addresses are unsupported.")
    if allowed and host.lower().rstrip(".") not in allowed:
        raise InputError("Image host is not in the permitted media domains.")
    return url


async def load_bytes(ref, remaining, session, allowed):
    if not isinstance(ref, str):
        raise InputError("Image URL must be a string.")
    if ref.startswith("data:"):
        head, sep, value = ref.partition(",")
        if (
            not sep
            or not head.lower().startswith("data:image/")
            or not head.lower().endswith(";base64")
        ):
            raise InputError("Expected a base64 image data URL.")
        if len(value) > 4 * ((remaining + 2) // 3):
            raise InputError("Combined image file size exceeds 32 MiB.", 413)
        try:
            data = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise InputError("Invalid base64 image data.") from exc
        if len(data) > remaining:
            raise InputError("Combined image file size exceeds 32 MiB.", 413)
        return data
    try:
        url = URL(ref)
        for _ in range(5):
            public_url(url, allowed)
            async with session.get(
                url, allow_redirects=False, headers={"Accept-Encoding": "identity"}
            ) as res:
                if (
                    res.status in {301, 302, 303, 307, 308}
                    and "Location" in res.headers
                ):
                    url = url.join(URL(res.headers["Location"]))
                    continue
                if res.status != 200:
                    raise InputError(f"Image download returned HTTP {res.status}.")
                if res.content_length is not None and res.content_length > remaining:
                    raise InputError("Combined image file size exceeds 32 MiB.", 413)
                data = bytearray()
                async for chunk in res.content.iter_chunked(65536):
                    if len(data) + len(chunk) > remaining:
                        raise InputError(
                            "Combined image file size exceeds 32 MiB.", 413
                        )
                    data.extend(chunk)
                return data
        raise InputError("Too many image URL redirects.")
    except (TimeoutError, ClientError, OSError, ValueError) as exc:
        raise InputError("Image URL could not be fetched.") from exc


def image_parts(body):
    parts = []

    def visit(obj):
        if isinstance(obj, list):
            for x in obj:
                visit(x)
        elif isinstance(obj, dict):
            kind = obj.get("type")
            if kind in ("image_url", "input_image"):
                if set(obj) - {"type", "image_url", "detail", "id"}:
                    raise InputError(
                        "Use an image URL without per-image processor overrides."
                    )
                value = obj.get("image_url")
                if isinstance(value, dict):
                    if set(value) - {"url", "detail"}:
                        raise InputError("Unsupported image URL parameters.")
                    parts.append((value, "url", value.get("url"), False))
                else:
                    parts.append((obj, "image_url", value, False))
            elif kind == "image":
                if set(obj) - {"type", "source", "cache_control"}:
                    raise InputError("Unsupported image block attributes.")
                source = obj.get("source", {})
                if not isinstance(source, dict):
                    raise InputError("Unsupported image source.")
                if source.get("type") == "url":
                    ref = source.get("url")
                elif source.get("type") == "base64" and isinstance(
                    source.get("data"), str
                ):
                    ref = f"data:{source.get('media_type', '')};base64,{source['data']}"
                else:
                    raise InputError("Unsupported image source.")
                parts.append((obj, "source", ref, True))
            elif kind in (
                "image_embeds",
                "image_embedding",
                "input_image_embeds",
                "video_url",
                "input_video",
            ):
                raise InputError("Only ordinary still-image inputs are enabled.")
            else:
                # Covers chat histories, Responses inputs and nested tool_result content.
                for key in ("messages", "input", "content", "prompt"):
                    if key in obj:
                        visit(obj[key])
            if (
                "multi_modal_data" in obj
                or "multi_modal_uuids" in obj
                or obj.get("file_id")
                and kind == "input_image"
            ):
                raise InputError(
                    "Use inline or public URL image parts for budgeted image inputs."
                )

    visit(body)
    return parts


def image_info(data):
    with Image.open(io.BytesIO(data)) as im:
        mime = FORMATS.get(im.format)
        if not mime:
            raise InputError("Unsupported image format.")
        width, height = im.size
        if width * height > MAX_PIXELS:
            raise InputError("Decoded image pixel count exceeds 48 megapixels.", 413)
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            width, height = height, width
        # GIF / APNG / WebP may carry multiple frames despite using an image block.
        return mime, (width, height), bool(getattr(im, "is_animated", False))


def native_single_tiles(width, height):
    # Qwen2VL smart_resize with factor 32, min 64 tiles, max 1024.
    w, h = round(width / 32), round(height / 32)
    if w * h > 1024:
        scale = math.sqrt(1024 / (width * height))
        w, h = max(1, math.floor(width * scale)), max(1, math.floor(height * scale))
    elif w * h < 64:
        scale = math.sqrt(64 / (width * height))
        w, h = math.ceil(width * scale), math.ceil(height * scale)
    return w * h


def convert(data, target):
    with Image.open(io.BytesIO(data)) as im:
        im.seek(0)
        oriented = ImageOps.exif_transpose(im)
        fitted = fit_to_size(oriented, target)
        buf = io.BytesIO()
        fitted.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()


async def prepare(body, session, allowed, parts=None):
    if parts is None:
        parts = image_parts(body)
    if not parts:
        return False
    if len(parts) > MAX_IMAGES:
        raise InputError("At most 4 images are allowed per request, including history.")
    if (
        not isinstance(body, dict)
        or body.get("mm_processor_kwargs")
        or body.get("media_io_kwargs")
    ):
        raise InputError(
            "Per-request media processor overrides are disabled for image requests."
        )
    images = []
    remaining = MAX_BYTES
    pixels = 0
    for owner, key, ref, anthropic in parts:
        data = await load_bytes(ref, remaining, session, allowed)
        remaining -= len(data)
        try:
            mime, size, animated = await asyncio.to_thread(image_info, data)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise InputError("Could not decode image header.") from exc
        except Image.DecompressionBombError as exc:
            raise InputError("Decoded image is too large.", 413) from exc
        pixels += size[0] * size[1]
        if pixels > MAX_PIXELS:
            raise InputError(
                "Combined decoded image pixel count exceeds 48 megapixels.", 413
            )
        images.append((owner, key, ref, anthropic, data, mime, animated, size))
    try:
        targets = plan_sizes([entry[-1] for entry in images], max_tokens=1024)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    for (owner, key, ref, anthropic, data, mime, animated, size), target in zip(
        images, targets
    ):
        # Preserve native single-image resizing except for pathological dimensions or too-large URL inlining.
        transcode = animated or (len(images) > 1 and size != target)
        if len(images) == 1:
            transcode |= native_single_tiles(*size) > 1024
        if not ref.startswith("data:") and len(data) > 8 * 1024**2:
            transcode = True
        if transcode:
            try:
                data = await asyncio.to_thread(convert, data, target)
            except (OSError, ValueError, SyntaxError) as exc:
                raise InputError("Could not resize image.") from exc
            mime = "image/png"
        elif ref.startswith("data:"):
            continue
        encoded = base64.b64encode(data).decode("ascii")
        owner[key] = (
            {"type": "base64", "media_type": mime, "data": encoded}
            if anthropic
            else f"data:{mime};base64,{encoded}"
        )
    return True


def end_headers(headers, removed=()):
    omit = (
        HOP
        | set(removed)
        | {
            x.strip().lower()
            for v in headers.getall("Connection", [])
            for x in v.split(",")
        }
    )
    return CIMultiDict((k, v) for k, v in headers.items() if k.lower() not in omit)


async def pipe(req):
    status = 400
    try:
        body = None
        headers = end_headers(req.headers, {"host", "content-length", "expect"})
        if req.body_exists:
            raw = await req.read()
            body = raw
            if (
                req.content_type == "application/json"
                or req.content_type.endswith("+json")
                or req.path.rstrip("/")
                in (
                    "/v1/chat/completions",
                    "/v1/responses",
                    "/v1/messages",
                    "/v1/messages/count_tokens",
                    "/tokenize",
                )
            ):
                try:
                    obj = json.loads(raw)
                except (ValueError, UnicodeError) as exc:
                    raise InputError("Invalid JSON body.") from exc
                parts = image_parts(obj)
                if parts:
                    async with req.app["slots"]:
                        await prepare(obj, req.app["remote"], req.app["allowed"], parts)
                    body = json.dumps(
                        obj, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                    if len(body) > MAX_BODY:
                        raise InputError("Prepared request body exceeds 32 MiB.", 413)
            # aiohttp.web has already decompressed supported request encodings.
            headers.popall("Content-Encoding", None)
    except web.HTTPRequestEntityTooLarge:
        status = 413
        msg = "Request body exceeds 32 MiB."
    except InputError as exc:
        status = exc.status
        msg = str(exc)
    else:
        try:
            if req.get("long_prefill") is not None:
                headers["Accept-Encoding"] = "identity"
            res = await req.app["upstream"].request(
                req.method,
                req.app["root"] + req.raw_path,
                data=body,
                headers=headers,
                allow_redirects=False,
            )
        except (TimeoutError, ClientError, OSError):
            return web.json_response(
                {
                    "error": {
                        "type": "upstream_unavailable",
                        "message": "Model upstream unavailable.",
                    }
                },
                status=503 if req.path == "/health" else 502,
            )
        async with res:
            stream = web.StreamResponse(
                status=res.status, headers=end_headers(res.headers)
            )
            await stream.prepare(req)
            async for chunk in res.content.iter_any():
                await stream.write(chunk)
                feed = req.get("long_prefill")
                if feed is not None and res.status == 200:
                    feed(chunk)
            await stream.write_eof()
            return stream
    return web.json_response(
        {"error": {"type": "invalid_request_error", "message": msg, "code": status}},
        status=status,
    )


async def resources(app):
    app["remote"] = ClientSession(
        connector=TCPConnector(resolver=PublicResolver(), limit=12),
        timeout=ClientTimeout(total=20),
        cookie_jar=DummyCookieJar(),
        auto_decompress=False,
        trust_env=False,
    )
    app["upstream"] = ClientSession(
        timeout=ClientTimeout(total=None, sock_connect=8),
        cookie_jar=DummyCookieJar(),
        auto_decompress=False,
        trust_env=False,
    )
    try:
        yield
    finally:
        await app["remote"].close()
        await app["upstream"].close()


def app(status_path="/tmp/qwen-admission.json"):
    from pathlib import Path

    from admission import Gate

    queue = Gate(Path(status_path))
    queue.schedule()
    server = web.Application(client_max_size=MAX_BODY, middlewares=[queue.middleware])
    server["root"] = os.getenv("BUDGET_UPSTREAM", "http://127.0.0.1:8001").rstrip("/")
    server["slots"] = asyncio.Semaphore(2)
    server["allowed"] = {
        h.strip().lower().rstrip(".")
        for h in os.getenv("IMAGE_ALLOWED_DOMAINS", "").split(",")
        if h.strip()
    }
    server.cleanup_ctx.append(resources)
    server.router.add_route("*", "/{path:.*}", pipe)
    return server


if __name__ == "__main__":
    web.run_app(
        app(),
        host=os.getenv("BUDGET_BIND", "0.0.0.0"),
        port=int(os.getenv("BUDGET_PORT", "8000")),
        access_log=None,
        handler_cancellation=True,
    )
