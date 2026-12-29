"""Safe, sandboxed tools for Executor Mode in the 
Universal Automation Agent.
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
