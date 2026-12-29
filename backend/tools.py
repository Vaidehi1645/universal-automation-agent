"""Safe, sandboxed tools for Executor Mode in the Universal Automation Agent.

Tools exposed to the agent:
- web_fetch: Fetch public HTTP(S) pages/data with SSRF protection, DNS pinning,
  redirect validation, size limits, and HTML-to-text extraction.
- save_text_file: Save text outputs inside a confined, per-session directory
  with strict filename and extension validation (no path traversal).
- parse_json_or_csv: Parse JSON or CSV strings into bounded, structured data.
- send_webhook: Send HTTP POST/PUT/PATCH payloads to public URLs with SSRF
  protection, DNS pinning, no redirects, and secret-safe error reporting.

Every tool returns a JSON-serializable dict with an ``ok`` boolean flag.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

# --------------------------------------------------------------------------- #
# Configuration & safety limits
# --------------------------------------------------------------------------- #
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_WEBHOOK_METHODS = frozenset({"POST", "PUT", "PATCH"})
ALLOWED_FILE_EXTENSIONS = frozenset(
    {".txt", ".md", ".csv", ".json", ".html", ".xml", ".log", ".yaml", ".yml", ".tsv"}
)

BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "instance-data",
    }
)
BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")

# Explicit defense-in-depth blocklist alongside Python's ``ip.is_global`` check.
_EXTRA_BLOCKED_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT (RFC 6598)
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # link-local & cloud metadata
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/96"),  # deprecated IPv4-compatible IPv6
    ipaddress.ip_network("64:ff9b:1::/48"),  # local-use NAT64
    ipaddress.ip_network("100::/64"),  # discard prefix
    ipaddress.ip_network("2001:db8::/32"),  # documentation
    ipaddress.ip_network("2002::/16"),  # 6to4 tunneling
    ipaddress.ip_network("fc00::/7"),  # unique local IPv6
    ipaddress.ip_network("fe80::/10"),  # link-local IPv6
    ipaddress.ip_network("ff00::/8"),  # multicast IPv6
)
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")

_FORBIDDEN_WEBHOOK_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
    }
)

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

MAX_URL_LENGTH = 2048
MAX_REDIRECTS = 5
MAX_TIMEOUT_SECONDS = 30.0
DEFAULT_TIMEOUT_SECONDS = 15.0

DEFAULT_FETCH_MAX_BYTES = 512 * 1024  # 512 KB raw download cap
MAX_FETCH_BYTES_LIMIT = 2 * 1024 * 1024  # 2 MB hard cap
MAX_FETCH_TEXT_CHARS = 20_000  # keeps LLM context bounded on free tiers

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_PARSE_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_MAX_ROWS = 500
HARD_MAX_ROWS = 2000

MAX_WEBHOOK_PAYLOAD_BYTES = 1 * 1024 * 1024  # 1 MB
MAX_WEBHOOK_RESPONSE_BYTES = 4096  # 4 KB

USER_AGENT = "UniversalAutomationAgent/0.1 (+https://github.com/Vaidehi1645/universal-automation-agent)"


# --------------------------------------------------------------------------- #
# SSRF protection & DNS-pinned HTTP helper
# --------------------------------------------------------------------------- #
class SSRFError(ValueError):
    """Raised when a URL is invalid or resolves to a disallowed address."""


@dataclass(frozen=True)
class _ResolvedTarget:
    scheme: str
    hostname: str
    port: int
    ip: str
    pinned_url: str
    host_header: str
    display_url: str  # safe scheme://host[:port] without path/query secrets


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if ``ip_str`` is a globally routable unicast IP."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(str(ip.ipv4_mapped))
        if ip.sixtofour is not None or ip.teredo is not None:
            return False
        if ip in _NAT64_WELL_KNOWN:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            return _is_public_ip(str(embedded_v4))

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False

    for network in _EXTRA_BLOCKED_NETWORKS:
        if ip.version == network.version and ip in network:
            return False

    return True


def _validate_url_syntax(url: str) -> tuple[str, str, int, str, str]:
    """Validate URL syntax and return (scheme, hostname, port, path, query)."""
    if not isinstance(url, str):
        raise SSRFError("URL must be a string.")
    cleaned = url.strip()
    if not cleaned:
        raise SSRFError("URL cannot be empty.")
    if len(cleaned) > MAX_URL_LENGTH:
        raise SSRFError(f"URL is too long (max {MAX_URL_LENGTH} characters).")
    if _CONTROL_CHAR_RE.search(cleaned):
        raise SSRFError("URL contains disallowed control characters.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SSRFError("Only http:// and https:// URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URLs with embedded credentials are not allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("URL is missing a hostname.")

    # Normalize for blocklist comparison (strip trailing DNS root dot).
    normalized = hostname.lower().rstrip(".")
    if not normalized:
        raise SSRFError("URL has an invalid hostname.")
    if normalized in BLOCKED_HOSTNAMES or normalized.endswith(BLOCKED_HOST_SUFFIXES):
        raise SSRFError("Requests to local or internal hostnames are blocked.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SSRFError("URL has an invalid port number.") from exc

    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise SSRFError("URL port must be between 1 and 65535.")

    path = parsed.path or "/"
    return scheme, normalized, port, path, parsed.query


def _resolve_public_ips(hostname: str, port: int) -> list[str]:
    """Resolve ``hostname`` and reject it if ANY returned address is non-public."""
    # Check literal IPs directly first so obfuscation or IPv6 zone IDs are rejected cleanly.
    if "%" in hostname:
        raise SSRFError("IPv6 zone identifiers are not allowed.")

    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None

    if literal is not None:
        ip_str = str(literal)
        if not _is_public_ip(ip_str):
            raise SSRFError("Requests to private, loopback, or internal IP addresses are blocked.")
        return [ip_str]

    try:
        infos = socket.getaddrinfo(hostname, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFError(f"Could not resolve hostname '{hostname}'.") from exc

    if not infos:
        raise SSRFError(f"Hostname '{hostname}' did not resolve to any IP address.")

    seen: set[str] = set()
    ipv4_addrs: list[str] = []
    ipv6_addrs: list[str] = []

    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        if "%" in ip_str:
            raise SSRFError("Requests to link-local IPv6 addresses are blocked.")
        if not _is_public_ip(ip_str):
            raise SSRFError("Requests to private, loopback, or internal IP addresses are blocked.")
        if ip_str not in seen:
            seen.add(ip_str)
            if ":" in ip_str:
                ipv6_addrs.append(ip_str)
            else:
                ipv4_addrs.append(ip_str)

    # Prefer IPv4 first for broader compatibility; every address above passed validation.
    return ipv4_addrs + ipv6_addrs


def _build_resolved_target(scheme: str, hostname: str, port: int, path: str, query: str, ip: str) -> _ResolvedTarget:
    default_port = 443 if scheme == "https" else 80
    ip_host = f"[{ip}]" if ":" in ip else ip
    orig_host = f"[{hostname}]" if ":" in hostname else hostname

    netloc = ip_host if port == default_port else f"{ip_host}:{port}"
    host_header = orig_host if port == default_port else f"{orig_host}:{port}"

    pinned_url = urlunsplit((scheme, netloc, path, query, ""))
    display_url = f"{scheme}://{host_header}"
    return _ResolvedTarget(
        scheme=scheme,
        hostname=hostname,
        port=port,
        ip=ip,
        pinned_url=pinned_url,
        host_header=host_header,
        display_url=display_url,
    )


async def _validate_and_resolve(url: str) -> _ResolvedTarget:
    """Validate URL syntax, resolve DNS in a worker thread, and pin to a public IP."""
    scheme, hostname, port, path, query = _validate_url_syntax(url)
    ips = await asyncio.to_thread(_resolve_public_ips, hostname, port)
    return _build_resolved_target(scheme, hostname, port, path, query, ips[0])


def _clamp_timeout(timeout: float) -> float:
    try:
        value = float(timeout)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return max(1.0, min(value, MAX_TIMEOUT_SECONDS))


def _is_text_content_type(content_type: str) -> bool:
    media_type = content_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return True
    if media_type.startswith("text/"):
        return True
    if media_type.endswith("+json") or media_type.endswith("+xml"):
        return True
    return media_type in {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/rss+xml",
        "application/atom+xml",
        "application/ld+json",
        "application/javascript",
        "application/x-www-form-urlencoded",
    }


def _build_pinned_request(
    client: httpx.AsyncClient,
    method: str,
    target: _ResolvedTarget,
    *,
    headers: dict[str, str] | None = None,
    content: bytes | None = None,
) -> httpx.Request:
    req_headers = {"Host": target.host_header, "User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    extensions: dict[str, Any] = {}
    if target.scheme == "https":
        # Preserve SNI and certificate hostname verification against the original domain.
        extensions["sni_hostname"] = target.hostname
    return client.build_request(
        method,
        target.pinned_url,
        headers=req_headers,
        content=content,
        extensions=extensions,
    )


async def _read_bounded(response: httpx.Response, limit: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    async for chunk in response.aiter_bytes():
        remaining = limit - total
        if remaining <= 0:
            truncated = True
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            total += remaining
            truncated = True
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), truncated


# --------------------------------------------------------------------------- #
# HTML-to-text helper (stdlib only)
# --------------------------------------------------------------------------- #
class _TextExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "head"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "header",
            "footer",
            "main",
            "pre",
            "blockquote",
            "hr",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = (re.sub(r"[ \t\f\v]+", " ", line).strip() for line in raw.splitlines())
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty)

    def get_title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()


def _extract_html_text(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.get_title(), parser.get_text()


# --------------------------------------------------------------------------- #
# Tool 1: web_fetch
# --------------------------------------------------------------------------- #
async def web_fetch(
    url: str,
    max_bytes: int = DEFAULT_FETCH_MAX_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch a public HTTP(S) URL with SSRF protection and DNS pinning."""
    try:
        limit = max(1024, min(int(max_bytes), MAX_FETCH_BYTES_LIMIT))
    except (TypeError, ValueError):
        limit = DEFAULT_FETCH_MAX_BYTES
    timeout_s = _clamp_timeout(timeout)

    current_url = url.strip() if isinstance(url, str) else ""
    try:
        async with httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s),
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                target = await _validate_and_resolve(current_url)
                request = _build_pinned_request(
                    client,
                    "GET",
                    target,
                    headers={"Accept": "text/html,application/json,text/plain,application/xml;q=0.9,*/*;q=0.1"},
                )
                response = await client.send(request, stream=True)
                try:
                    if response.is_redirect and "location" in response.headers:
                        location = response.headers["location"].strip()
                        await response.aclose()
                        if not location:
                            return {"ok": False, "error": "Server returned an empty redirect location."}
                        # Resolve relative redirects against the original (unpinned) URL.
                        current_url = urljoin(current_url, location)
                        continue

                    status_code = response.status_code
                    content_type = response.headers.get("content-type", "")
                    if not _is_text_content_type(content_type):
                        media_type = content_type.split(";", 1)[0].strip() or "unknown"
                        return {
                            "ok": False,
                            "status_code": status_code,
                            "url": current_url,
                            "error": f"Unsupported binary content type ({media_type}). Only text/JSON/XML/HTML are supported.",
                        }

                    raw, bytes_truncated = await _read_bounded(response, limit)
                    encoding = response.encoding or "utf-8"
                    try:
                        decoded = raw.decode(encoding, errors="replace")
                    except LookupError:
                        decoded = raw.decode("utf-8", errors="replace")

                    media_type = content_type.split(";", 1)[0].strip().lower()
                    title = ""
                    if media_type in {"text/html", "application/xhtml+xml"}:
                        title, text = _extract_html_text(decoded)
                    else:
                        text = decoded

                    text_truncated = len(text) > MAX_FETCH_TEXT_CHARS
                    if text_truncated:
                        text = text[:MAX_FETCH_TEXT_CHARS]

                    result: dict[str, Any] = {
                        "ok": 200 <= status_code < 400,
                        "url": current_url,
                        "status_code": status_code,
                        "content_type": media_type or "text/plain",
                        "content": text,
                        "bytes_read": len(raw),
                        "truncated": bytes_truncated or text_truncated,
                    }
                    if title:
                        result["title"] = title
                    if not result["ok"]:
                        result["error"] = f"Request returned HTTP {status_code}."
                    return result
                finally:
                    await response.aclose()

        return {"ok": False, "error": f"Too many redirects (exceeded {MAX_REDIRECTS})."}
    except SSRFError as exc:
        return {"ok": False, "error": str(exc)}
    except httpx.TimeoutException:
        return {"ok": False, "error": f"Request timed out after {timeout_s:.0f}s."}
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"HTTP request failed ({type(exc).__name__})."}
    except OSError:
        return {"ok": False, "error": "Network connection failed."}


# --------------------------------------------------------------------------- #
# Tool 2: save_text_file
# --------------------------------------------------------------------------- #
def _session_subdir_name(session_id: str) -> str:
    # Hash the session token so raw cookies are never written as directory names.
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


def save_text_file(
    filename: str,
    content: str,
    *,
    session_id: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Save UTF-8 text content inside a sandboxed output directory."""
    if not isinstance(filename, str) or not filename.strip():
        return {"ok": False, "error": "Filename cannot be empty."}
    if not isinstance(content, str):
        return {"ok": False, "error": "Content must be a string."}

    raw_name = filename.strip()
    if "\x00" in raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        return {"ok": False, "error": "Use a plain filename without folders, '..', or path separators."}
    if not _SAFE_FILENAME_RE.match(raw_name):
        return {
            "ok": False,
            "error": "Filename may only contain letters, numbers, '.', '_', and '-', and cannot start with a dot.",
        }

    suffix = Path(raw_name).suffix.lower()
    if not suffix:
        safe_name = f"{raw_name}.txt"
    elif suffix in ALLOWED_FILE_EXTENSIONS:
        safe_name = raw_name
    else:
        allowed = ", ".join(sorted(ALLOWED_FILE_EXTENSIONS))
        return {"ok": False, "error": f"Unsupported file extension '{suffix}'. Allowed: {allowed}."}

    encoded = content.encode("utf-8")
    if len(encoded) > MAX_FILE_BYTES:
        return {"ok": False, "error": f"File content exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."}

    root = (output_dir or DEFAULT_OUTPUT_DIR).resolve()
    base = root / _session_subdir_name(session_id) if session_id else root

    try:
        if base.is_symlink():
            return {"ok": False, "error": "Refusing to write through a symlinked directory."}
        base.mkdir(parents=True, exist_ok=True)
        resolved_base = base.resolve()
        if not resolved_base.is_relative_to(root):
            return {"ok": False, "error": "Target directory escapes the output sandbox."}

        target = resolved_base / safe_name
        if target.is_symlink():
            return {"ok": False, "error": "Refusing to overwrite a symlink."}
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_base):
            return {"ok": False, "error": "Target path escapes the output sandbox."}

        resolved_target.write_bytes(encoded)
    except OSError:
        return {"ok": False, "error": "Could not write the file to disk."}

    rel_parts = ["outputs", resolved_base.name, safe_name] if session_id else ["outputs", safe_name]
    return {
        "ok": True,
        "filename": safe_name,
        "relative_path": "/".join(rel_parts),
        "size_bytes": len(encoded),
    }


# --------------------------------------------------------------------------- #
# Tool 3: parse_json_or_csv
# --------------------------------------------------------------------------- #
def _normalize_headers(raw_headers: list[str]) -> list[str]:
    headers: list[str] = []
    counts: dict[str, int] = {}
    for index, value in enumerate(raw_headers, start=1):
        name = value.strip() or f"col_{index}"
        count = counts.get(name, 0) + 1
        counts[name] = count
        headers.append(name if count == 1 else f"{name}_{count}")
    return headers


def _parse_json(text: str, max_rows: int) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}.",
        }

    if isinstance(parsed, list):
        truncated = len(parsed) > max_rows
        return {
            "ok": True,
            "format": "json",
            "data_type": "array",
            "item_count": len(parsed),
            "truncated": truncated,
            "data": parsed[:max_rows],
        }
    if isinstance(parsed, dict):
        return {
            "ok": True,
            "format": "json",
            "data_type": "object",
            "keys": list(parsed.keys())[:100],
            "data": parsed,
        }
    return {
        "ok": True,
        "format": "json",
        "data_type": type(parsed).__name__,
        "data": parsed,
    }


def _parse_csv(text: str, max_rows: int) -> dict[str, Any]:
    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        pass

    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        raw_rows = [row for row in reader if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        return {"ok": False, "error": f"Invalid CSV: {exc}."}

    if not raw_rows:
        return {"ok": False, "error": "CSV data contains no non-empty rows."}

    columns = _normalize_headers(raw_rows[0])
    data_rows = raw_rows[1:]
    truncated = len(data_rows) > max_rows

    rows: list[dict[str, Any]] = []
    for raw_row in data_rows[:max_rows]:
        record: dict[str, Any] = {}
        for idx, col in enumerate(columns):
            record[col] = raw_row[idx] if idx < len(raw_row) else ""
        if len(raw_row) > len(columns):
            record["_extra"] = raw_row[len(columns) :]
        rows.append(record)

    return {
        "ok": True,
        "format": "csv",
        "delimiter": delimiter,
        "columns": columns,
        "row_count": len(data_rows),
        "truncated": truncated,
        "rows": rows,
    }


def parse_json_or_csv(
    data: str,
    format: Literal["auto", "json", "csv"] = "auto",
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Parse raw JSON or CSV text into structured Python data."""
    if not isinstance(data, str):
        return {"ok": False, "error": "Input data must be a string."}
    if len(data.encode("utf-8")) > MAX_PARSE_BYTES:
        return {"ok": False, "error": f"Input exceeds the {MAX_PARSE_BYTES // (1024 * 1024)} MB limit."}

    text = data.lstrip("\ufeff").strip()
    if not text:
        return {"ok": False, "error": "Input data is empty."}

    fmt = (format or "auto").strip().lower()
    if fmt not in {"auto", "json", "csv"}:
        return {"ok": False, "error": "Format must be 'auto', 'json', or 'csv'."}

    try:
        row_limit = max(1, min(int(max_rows), HARD_MAX_ROWS))
    except (TypeError, ValueError):
        row_limit = DEFAULT_MAX_ROWS

    if fmt == "json":
        return _parse_json(text, row_limit)
    if fmt == "csv":
        return _parse_csv(text, row_limit)

    # Auto-detect: structured JSON starts with '{' or '['.
    if text[0] in "{[":
        return _parse_json(text, row_limit)
    return _parse_csv(text, row_limit)


# --------------------------------------------------------------------------- #
# Tool 4: send_webhook
# --------------------------------------------------------------------------- #
def _sanitize_webhook_headers(headers: dict[str, str] | None) -> tuple[dict[str, str], str | None]:
    if headers is None:
        return {}, None
    if not isinstance(headers, dict):
        return {}, "Headers must be a JSON object mapping header names to string values."

    cleaned: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not isinstance(value, str):
            return {}, "Header names and values must be strings."
        name = key.strip()
        if not name or not _HEADER_NAME_RE.match(name):
            return {}, f"Invalid header name '{name}'."
        if name.lower() in _FORBIDDEN_WEBHOOK_HEADERS:
            return {}, f"Overriding the '{name}' header is not allowed."
        if _CONTROL_CHAR_RE.search(value):
            return {}, f"Header '{name}' contains disallowed control characters."
        cleaned[name] = value
    return cleaned, None


def _encode_webhook_payload(
    payload: dict[str, Any] | list[Any] | str,
    headers: dict[str, str],
) -> tuple[bytes, str | None]:
    has_content_type = any(k.lower() == "content-type" for k in headers)

    if isinstance(payload, (dict, list)):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if not has_content_type:
            headers["Content-Type"] = "application/json"
        return body, None

    if isinstance(payload, str):
        body = payload.encode("utf-8")
        if not has_content_type:
            stripped = payload.strip()
            if stripped.startswith(("{", "[")):
                try:
                    json.loads(stripped)
                    headers["Content-Type"] = "application/json"
                except json.JSONDecodeError:
                    headers["Content-Type"] = "text/plain; charset=utf-8"
            else:
                headers["Content-Type"] = "text/plain; charset=utf-8"
        return body, None

    return b"", "Payload must be a JSON object, array, or string."


async def send_webhook(
    url: str,
    payload: dict[str, Any] | list[Any] | str,
    headers: dict[str, str] | None = None,
    method: str = "POST",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Send a webhook request to a public HTTP(S) URL with SSRF protection.

    Redirects are never followed, and full URLs (which may contain secret tokens)
    are omitted from error messages.
    """
    http_method = (method or "POST").strip().upper()
    if http_method not in ALLOWED_WEBHOOK_METHODS:
        allowed = ", ".join(sorted(ALLOWED_WEBHOOK_METHODS))
        return {"ok": False, "error": f"Unsupported webhook method '{http_method}'. Allowed: {allowed}."}

    clean_headers, header_err = _sanitize_webhook_headers(headers)
    if header_err:
        return {"ok": False, "error": header_err}

    body, payload_err = _encode_webhook_payload(payload, clean_headers)
    if payload_err:
        return {"ok": False, "error": payload_err}
    if len(body) > MAX_WEBHOOK_PAYLOAD_BYTES:
        return {
            "ok": False,
            "error": f"Webhook payload exceeds the {MAX_WEBHOOK_PAYLOAD_BYTES // (1024 * 1024)} MB limit.",
        }

    timeout_s = _clamp_timeout(timeout)

    try:
        target = await _validate_and_resolve(url)
    except SSRFError as exc:
        return {"ok": False, "error": str(exc)}

    try:
        async with httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s),
        ) as client:
            request = _build_pinned_request(
                client,
                http_method,
                target,
                headers=clean_headers,
                content=body,
            )
            response = await client.send(request, stream=True)
            try:
                raw_preview, truncated = await _read_bounded(response, MAX_WEBHOOK_RESPONSE_BYTES)
                preview = raw_preview.decode("utf-8", errors="replace")
                status_code = response.status_code

                if response.is_redirect:
                    return {
                        "ok": False,
                        "status_code": status_code,
                        "target": target.display_url,
                        "error": "Webhook target returned a redirect, which is blocked for security.",
                    }

                result: dict[str, Any] = {
                    "ok": 200 <= status_code < 300,
                    "status_code": status_code,
                    "target": target.display_url,
                    "response_preview": preview,
                    "truncated": truncated,
                }
                if not result["ok"]:
                    result["error"] = f"Webhook returned HTTP {status_code}."
                return result
            finally:
                await response.aclose()
    except httpx.TimeoutException:
        return {"ok": False, "error": f"Webhook request timed out after {timeout_s:.0f}s."}
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"Webhook request failed ({type(exc).__name__})."}
    except OSError:
        return {"ok": False, "error": "Network connection failed while sending webhook."}


# --------------------------------------------------------------------------- #
# Provider-agnostic tool schemas & dispatcher (used by backend/agent.py)
# --------------------------------------------------------------------------- #
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "web_fetch",
        "description": (
            "Fetch text, HTML, JSON, or XML content from a public http(s) URL. "
            "Blocks private/local/internal IPs and returns cleaned readable text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The public http:// or https:// URL to fetch.",
                },
                "max_bytes": {
                    "type": "integer",
                    "description": f"Optional download byte cap (default {DEFAULT_FETCH_MAX_BYTES}).",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "save_text_file",
        "description": (
            "Save UTF-8 text output (notes, markdown, CSV, JSON, HTML, etc.) to a safe "
            "filename inside this session's output folder."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Plain filename with an allowed text extension (e.g. report.md, data.csv).",
                },
                "content": {
                    "type": "string",
                    "description": "UTF-8 text content to write.",
                },
            },
            "required": ["filename", "content"],
        },
    },
    {
        "name": "parse_json_or_csv",
        "description": "Parse raw JSON or CSV text into structured data for inspection or transformation.",
        "parameters": {
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "Raw JSON or CSV text to parse.",
                },
                "format": {
                    "type": "string",
                    "enum": ["auto", "json", "csv"],
                    "description": "Input format; defaults to 'auto'.",
                },
                "max_rows": {
                    "type": "integer",
                    "description": f"Maximum array items or CSV rows to return (default {DEFAULT_MAX_ROWS}).",
                },
            },
            "required": ["data"],
        },
    },
    {
        "name": "send_webhook",
        "description": (
            "Send an HTTP POST, PUT, or PATCH payload to a public webhook URL. "
            "Blocks private/local/internal IPs and does not follow redirects."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Public http:// or https:// webhook URL.",
                },
                "payload": {
                    "description": "JSON object, JSON array, or string body to send.",
                },
                "headers": {
                    "type": "object",
                    "description": "Optional extra HTTP headers (string keys and values).",
                },
                "method": {
                    "type": "string",
                    "enum": ["POST", "PUT", "PATCH"],
                    "description": "HTTP method; defaults to 'POST'.",
                },
            },
            "required": ["url", "payload"],
        },
    },
]

TOOL_NAMES = frozenset(schema["name"] for schema in TOOL_SCHEMAS)


async def execute_tool(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Dispatch a tool call by name with basic argument validation."""
    if name not in TOOL_NAMES:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    params = args if isinstance(args, dict) else {}

    try:
        if name == "web_fetch":
            return await web_fetch(
                url=params.get("url", ""),
                max_bytes=params.get("max_bytes", DEFAULT_FETCH_MAX_BYTES),
            )
        if name == "save_text_file":
            return save_text_file(
                filename=params.get("filename", ""),
                content=params.get("content", ""),
                session_id=session_id,
            )
        if name == "parse_json_or_csv":
            return parse_json_or_csv(
                data=params.get("data", ""),
                format=params.get("format", "auto"),
                max_rows=params.get("max_rows", DEFAULT_MAX_ROWS),
            )
        if name == "send_webhook":
            return await send_webhook(
                url=params.get("url", ""),
                payload=params.get("payload", {}),
                headers=params.get("headers"),
                method=params.get("method", "POST"),
            )
    except Exception as exc:
        return {"ok": False, "error": f"Tool '{name}' failed unexpectedly ({type(exc).__name__})."}

    return {"ok": False, "error": f"Tool '{name}' is not wired up."}
```
