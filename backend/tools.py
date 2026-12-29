""Safe, sandboxed tools for Executor Mode in the Universal Automation Agent.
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
    ipaddress.ip_network("::/96"),  # deprecated IPv4-compatible 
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
