"""Image URL ingestion, size-bounded fetching, and 2048px preprocessing."""

from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import re
import socket
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from PIL import Image

_NAT64 = ipaddress.ip_network("64:ff9b::/96")  # carries an IPv4 address in its last 32 bits
HTTP_URL_RE = re.compile(r"https?://[^\s,<>\"']+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ImageSource:
    """Normalized image input descriptor (either remote URL or local file path)."""

    kind: str  # "url" or "file"
    value: str
    label: str


def normalize_image_url(url: str) -> str:
    """Convert common share links (GitHub blob, Google Drive, Dropbox) to direct download URLs."""
    u = url.strip().rstrip(").,;]")
    m_gh = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$", u)
    if m_gh:
        return f"https://raw.githubusercontent.com/{m_gh.group(1)}/{m_gh.group(2)}/{m_gh.group(3)}"

    m_gd = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", u)
    if m_gd:
        return f"https://drive.google.com/uc?export=download&id={m_gd.group(1)}"

    m_gd2 = re.search(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)", u)
    if m_gd2:
        return f"https://drive.google.com/uc?export=download&id={m_gd2.group(1)}"

    if "dropbox.com" in u and "dl=0" in u:
        return u.replace("dl=0", "dl=1")
    return u


def url_to_label(url: str, fallback_idx: int) -> str:
    """Derive a concise display filename from an image URL."""
    parsed = urllib.parse.urlparse(url)
    name = Path(urllib.parse.unquote(parsed.path)).name
    if not name or "." not in name:
        host = parsed.netloc.split(":")[0] or "image"
        name = f"{host}_{fallback_idx}.png"
    return name[:60]


def parse_image_urls(urls_text: str | None) -> list[str]:
    """Extract normalized HTTP/HTTPS image URLs from multiline or comma-separated text."""
    if not urls_text or not urls_text.strip():
        return []
    found: list[str] = []
    for line in urls_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for match in HTTP_URL_RE.finditer(stripped):
            found.append(normalize_image_url(match.group(0)))
    return found


def collect_image_sources(
    urls_text: str | None,
    multi_files: list | None,
    single_image: str | None,
) -> list[ImageSource]:
    """Collect deduplicated URL and local file sources in submission order."""
    sources: list[ImageSource] = []
    seen: set[tuple[str, str]] = set()

    for idx, url in enumerate(parse_image_urls(urls_text), start=1):
        key = ("url", url)
        if key not in seen:
            seen.add(key)
            sources.append(ImageSource(kind="url", value=url, label=url_to_label(url, idx)))

    def _add_file(item: object) -> None:
        if not item:
            return
        path_str = item if isinstance(item, str) else getattr(item, "name", None)
        if path_str and ("file", path_str) not in seen and Path(path_str).is_file():
            seen.add(("file", path_str))
            sources.append(ImageSource(kind="file", value=path_str, label=Path(path_str).name))

    if multi_files:
        for f in multi_files:
            _add_file(f)
    _add_file(single_image)
    return sources


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so alpha areas don't turn black."""
    from PIL import Image as PILImage

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = PILImage.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def pad_to_2048(img: Image.Image) -> Image.Image:
    """Resize long edge to 2048 and pad on gray (127, 127, 127) 2048x2048 canvas."""
    from PIL import Image as PILImage
    from PIL import ImageOps

    return ImageOps.pad(
        flatten_alpha(ImageOps.exif_transpose(img)),
        (2048, 2048),
        method=PILImage.Resampling.BICUBIC,
        color=(127, 127, 127),
    )


def png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def encode_pil_2048(img: Image.Image) -> str:
    """Pad an image to the model's 2048x2048 canvas and encode it as a PNG data URL."""
    return png_data_url(pad_to_2048(img))


def encode_image_2048(image_path: str) -> str:
    """Load an image from disk and encode it as a 2048x2048 PNG data URL."""
    from PIL import Image as PILImage

    with PILImage.open(image_path) as img:
        return encode_pil_2048(img)


def encode_image_bytes_2048(raw_bytes: bytes) -> str:
    """Decode raw image bytes and encode them as a 2048x2048 PNG data URL."""
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(raw_bytes)) as img:
        return encode_pil_2048(img)


async def public_addresses(host: str, port: int) -> list[str]:
    """Resolve a host, refusing it if any of its addresses is not on the public internet."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    for address in addresses:
        ip = ipaddress.ip_address(address)
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if not ip.is_global or ip.is_multicast:
            raise ValueError(f"{host} resolves to a non-public address.")
    return addresses


class PublicOnlyTransport(httpx.AsyncBaseTransport):
    """Limits a client to public hosts, so user-supplied URLs can't reach internal services.

    Each hop of a redirect passes through here. The request is sent to the address that was
    checked rather than to the hostname, so a second DNS lookup can't give a different answer.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.raw_host.decode("ascii")
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        addresses = await public_addresses(host, port)
        for i, address in enumerate(addresses):
            pinned = httpx.Request(
                request.method,
                request.url.copy_with(host=address),
                headers=request.headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": host},
            )
            try:
                return await self._inner.handle_async_request(pinned)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if i == len(addresses) - 1:
                    raise
        raise httpx.ConnectError(f"{host} has no addresses.")

    async def aclose(self) -> None:
        await self._inner.aclose()


async def fetch_image_bytes(
    client: httpx.AsyncClient,
    url: str,
    max_bytes: int = 25 * 1024 * 1024,
) -> bytes:
    """Stream an image URL with content-type validation and strict byte-size cap."""
    async with client.stream("GET", url) as resp:
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()
        if "text/html" in ctype:
            raise ValueError("URL returned an HTML page instead of an image file.")

        content_length = resp.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > max_bytes:
            raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MB size limit.")

        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MB size limit.")
            chunks.append(chunk)
        return b"".join(chunks)
