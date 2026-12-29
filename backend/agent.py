"""4-mode single-agent state machine for the Universal Automation Agent.

Modes:
1. interviewer: Clarifies the user's automation goal in plain language.
2. planner: Drafts a structured Execution Contract for the user to confirm.
3. guide: Walks the user through zero-tab-switching API key / credential setup.
4. executor: Runs the confirmed contract with bounded LLM tool calling
   (via ``backend/tools.py``) and streams live SSE events.

Supports free-tier REST providers using ``httpx`` (no extra SDKs required):
- Gemini API (Google AI Studio, ``x-goog-api-key`` header):
  default ``gemini-3.8-flash``, fallback ``gemini-3.5-flash-lite``.
- Groq API (OpenAI-compatible endpoint, ``Authorization: Bearer`` header):
  configurable via ``GROQ_BASE_URL``, ``GROQ_MODEL``, and ``GROQ_FALLBACK_MODEL``.

This module intentionally avoids importing ``backend.main`` at runtime to prevent
circular imports; it works with any session object exposing the Phase 1 fields.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from backend.tools import TOOL_NAMES, TOOL_SCHEMAS, execute_tool

# --------------------------------------------------------------------------- #
# Provider configuration (free-tier defaults, overridable via env vars)
# --------------------------------------------------------------------------- #
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

DEFAULT_GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

GUIDES_PATH = Path(__file__).resolve().parent / "guides.json"

LLM_TIMEOUT_SECONDS = 45.0
VERIFY_TIMEOUT_SECONDS = 15.0
MAX_HISTORY_MESSAGES = 24
MAX_TOOL_ITERATIONS = 8
MAX_TOOL_RESULT_CHARS = 12_000
MAX_RETRIES_PER_REQUEST = 2

_FALLBACK_HTTP_STATUSES = frozenset({404, 429, 500, 502, 503, 504})

_CRED_PLACEHOLDER_RE = re.compile(r"\{\{cred:([A-Za-z0-9_.-]{1,64})\}\}")
_LIKELY_KEY_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_-]{20,})"
)
_CONFIRM_WORDS_RE = re.compile(
    r"^\s*(?:confirm|confirmed|approve|approved|yes|yep|yeah|looks good|go ahead|run it|start|proceed|execute)"
    r"[\s.!]*$",
    re.IGNORECASE,
)
_PLAN_REQUEST_RE = re.compile(
    r"\b(?:make|create|draft|show|write)\s+(?:the\s+|a\s+)?(?:plan|contract)\b",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# Built-in fallback guides used until Phase 3 adds backend/guides.json.
_BUILTIN_GUIDES: dict[str, dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "title": "Set up a free Gemini API key (Google AI Studio)",
        "url": "https://aistudio.google.com/apikey",
        "note": "Free tier requires no credit card.",
        "steps": [
            "Open Google AI Studio API Keys (https://aistudio.google.com/apikey).",
            "Sign in with your Google account and click 'Create API key'.",
            "Copy the generated key and paste it into the secure API Key box (not into chat).",
            "Select Gemini as your provider and save — your key stays only in server memory for this session.",
        ],
    },
    "groq": {
        "id": "groq",
        "title": "Set up a free Groq API key",
        "url": "https://console.groq.com/keys",
        "note": "Fast OpenAI-compatible free tier.",
        "steps": [
            "Open Groq Console API Keys (https://console.groq.com/keys).",
            "Create a free account or sign in, then click 'Create API Key'.",
            "Copy the generated key and paste it into the secure API Key box (not into chat).",
            "Select Groq as your provider and save — your key stays only in server memory for this session.",
        ],
    },
}

# --------------------------------------------------------------------------- #
# Mode & session helpers (duck-typed to match backend/main.py)
# --------------------------------------------------------------------------- #
MODE_INTERVIEWER = "interviewer"
MODE_PLANNER = "planner"
MODE_GUIDE = "guide"
MODE_EXECUTOR = "executor"


def _get_mode(session: Any) -> str:
    mode = session.mode
    return mode.value if isinstance(mode, Enum) else str(mode)


def _set_mode(session: Any, mode_value: str) -> None:
    current = session.mode
    if isinstance(current, Enum):
        session.mode = type(current)(mode_value)
    else:
        session.mode = mode_value
    session.emit("status", session.public_state())


def _append_history(session: Any, role: str, content: str) -> None:
    session.history.append({"role": role, "content": content})
    # Bound in-memory history so long sessions stay within free-tier context limits.
    if len(session.history) > MAX_HISTORY_MESSAGES * 2:
        del session.history[: len(session.history) - MAX_HISTORY_MESSAGES * 2]


def _emit_message(session: Any, content: str, *, store: bool = True) -> None:
    safe_text = _redact_secrets(content, session)
    if store:
        _append_history(session, "assistant", safe_text)
    session.emit("message", {"role": "assistant", "content": safe_text})


def _emit_step(session: Any, number: int, label: str, status: str) -> None:
    session.emit(
        "step",
        {"number": number, "label": _redact_secrets(label, session), "status": status},
    )


def _emit_log(session: Any, text: str, level: str = "info") -> None:
    session.emit("log", {"level": level, "text": _redact_secrets(text, session)})


def _redact_secrets(text: str, session: Any) -> str:
    """Replace any session API key or stored credential values before emitting/storing."""
    if not text:
        return text
    redacted = text
    secrets_to_hide: list[str] = []
    api_key = getattr(session, "api_key", None)
    if isinstance(api_key, str) and len(api_key) >= 6:
        secrets_to_hide.append(api_key)
    creds = getattr(session, "credentials", None)
    if isinstance(creds, dict):
        for val in creds.values():
            if isinstance(val, str) and len(val) >= 6:
                secrets_to_hide.append(val)
    # Replace longer secrets first to prevent partial leaks.
    for secret in sorted(set(secrets_to_hide), key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _substitute_credentials(value: Any, credentials: dict[str, str]) -> tuple[Any, list[str]]:
    """Replace ``{{cred:name}}`` placeholders inside tool args with session credentials."""
    missing: list[str] = []

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            def _repl(match: re.Match[str]) -> str:
                key = match.group(1)
                if key in credentials and credentials[key]:
                    return credentials[key]
                missing.append(key)
                return match.group(0)

            return _CRED_PLACEHOLDER_RE.sub(_repl, node)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        return node

    return _walk(value), sorted(set(missing))


def _bound_json_text(data: Any, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return json.dumps(
        {
            "ok": bool(data.get("ok")) if isinstance(data, dict) else True,
            "truncated_for_context": True,
            "preview": text[: max(200, limit - 120)],
        },
        ensure_ascii=False,
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model text, stripping markdown code fences if present."""
    if not text:
        return None
    cleaned = text.strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


# --------------------------------------------------------------------------- #
# Guides & credentials helpers (Phase 3 drops in backend/guides.json)
# --------------------------------------------------------------------------- #
def load_guides(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load setup guides from ``backend/guides.json`` with built-in provider fallbacks."""
    guides = dict(_BUILTIN_GUIDES)
    guide_file = path or GUIDES_PATH
    if guide_file.is_file():
        try:
            raw = json.loads(guide_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, entry in raw.items():
                    if isinstance(key, str) and isinstance(entry, dict):
                        guides[key] = entry
            elif isinstance(raw, list):
                for entry in raw:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                        guides[entry["id"]] = entry
        except (OSError, json.JSONDecodeError):
            pass
    return guides


def set_credential(session: Any, key: str, value: str) -> dict[str, Any]:
    """Store a user-supplied automation credential in session memory safely."""
    clean_key = key.strip() if isinstance(key, str) else ""
    clean_value = value.strip() if isinstance(value, str) else ""
    if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", clean_key):
        return {"ok": False, "error": "Invalid credential name."}
    if not clean_value or "\x00" in clean_value:
        return {"ok": False, "error": "Credential value cannot be empty."}
    session.credentials[clean_key] = clean_value
    return {"ok": True, "key": clean_key, **session.public_state()}


def _missing_credentials(session: Any) -> list[dict[str, Any]]:
    contract = session.contract
    if not isinstance(contract, dict):
        return []
    required = contract.get("required_credentials")
    if not isinstance(required, list):
        return []
    missing: list[dict[str, Any]] = []
    for item in required:
        if not isinstance(item, dict):
            continue
        if item.get("optional"):
            continue
        key = str(item.get("key", "")).strip()
        if not key:
            continue
        if not session.credentials.get(key):
            missing.append(item)
    return missing


def _emit_guide_payload(session: Any, guide_id: str, missing: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    guides = load_guides()
    entry = guides.get(guide_id) or {
        "id": guide_id,
        "title": f"Provide {guide_id.replace('_', ' ')}",
        "steps": [
            f"Locate or create your {guide_id.replace('_', ' ')}.",
            "Enter it in the secure setup panel (avoid pasting secrets into plain chat).",
        ],
    }
    payload: dict[str, Any] = {
        "guide_id": guide_id,
        "title": entry.get("title", guide_id),
        "url": entry.get("url"),
        "note": entry.get("note"),
        "steps": entry.get("steps", []),
        "missing": missing or [],
    }
    session.emit("guide", payload)
    return payload


# --------------------------------------------------------------------------- #
# LLM errors & provider helpers (Gemini + Groq OpenAI-compatible)
# --------------------------------------------------------------------------- #
class LLMError(RuntimeError):
    """Safe, user-facing LLM error that never contains API keys or raw URLs."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class _ProviderConfig:
    provider: str
    models: tuple[str, ...]
    groq_base_url: str = DEFAULT_GROQ_BASE_URL


def _provider_config(provider: str) -> _ProviderConfig:
    prov = (provider or "").strip().lower()
    if prov == "gemini":
        primary = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        fallback = os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK_MODEL).strip()
        models = tuple(dict.fromkeys(m for m in (primary, fallback) if m))
        return _ProviderConfig(provider="gemini", models=models)
    if prov == "groq":
        primary = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        fallback = os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_GROQ_FALLBACK_MODEL).strip()
        base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip().rstrip("/") or DEFAULT_GROQ_BASE_URL
        models = tuple(dict.fromkeys(m for m in (primary, fallback) if m))
        return _ProviderConfig(provider="groq", models=models, groq_base_url=base_url)
    raise LLMError(f"Unsupported provider '{prov}'. Choose 'gemini' or 'groq'.")


def _safe_http_error(provider: str, status_code: int) -> LLMError:
    label = "Gemini" if provider == "gemini" else "Groq"
    if status_code in (401, 403):
        return LLMError(f"Your {label} API key was rejected (HTTP {status_code}). Please check and re-enter it.")
    if status_code == 429:
        return LLMError(
            f"{label} rate limit reached (HTTP 429). Please wait a moment and try again.",
            retryable=True,
            status_code=status_code,
        )
    if status_code == 404:
        return LLMError(
            f"The configured {label} model was not found (HTTP 404).",
            retryable=True,
            status_code=status_code,
        )
    if status_code in _FALLBACK_HTTP_STATUSES:
        return LLMError(
            f"{label} is temporarily unavailable (HTTP {status_code}). Please try again shortly.",
            retryable=True,
            status_code=status_code,
        )
    return LLMError(f"{label} returned an error (HTTP {status_code}).", status_code=status_code)


def _gemini_tool_declarations() -> list[dict[str, Any]]:
    return [
        {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["parameters"],
        }
        for schema in TOOL_SCHEMAS
    ]


def _openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
            },
        }
        for schema in TOOL_SCHEMAS
    ]


def _history_to_gemini_contents(history: list[dict[str, str]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Hello"}]})
    elif contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "Continue."}]})
    if contents[-1]["role"] == "model":
        contents.append(
            {"role": "user", "parts": [{"text": "Please respond with the requested JSON object."}]}
        )
    return contents


def _history_to_openai_messages(system_prompt: str, history: list[dict[str, str]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        role = msg.get("role", "user")
        if role not in ("user", "assistant"):
            role = "user"
        text = str(msg.get("content", "")).strip()
        if text:
            messages.append({"role": role, "content": text})
    return messages


# --------------------------------------------------------------------------- #
# Live API key verification
# --------------------------------------------------------------------------- #
async def verify_api_key(provider: str, api_key: str) -> dict[str, Any]:
    """Verify a Gemini or Groq API key with a live, read-only models request."""
    clean_key = api_key.strip() if isinstance(api_key, str) else ""
    if len(clean_key) < 10 or not clean_key.isascii() or any(c.isspace() for c in clean_key):
        return {"ok": False, "error": "That does not look like a valid API key."}

    try:
        cfg = _provider_config(provider)
    except LLMError as exc:
        return {"ok": False, "error": str(exc)}

    if cfg.provider == "gemini":
        url = f"{GEMINI_BASE_URL}/models"
        headers = {"x-goog-api-key": clean_key}
        label = "Gemini"
    else:
        url = f"{cfg.groq_base_url}/models"
        headers = {"Authorization": f"Bearer {clean_key}"}
        label = "Groq"

    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(VERIFY_TIMEOUT_SECONDS),
        ) as client:
            resp = await client.get(url, headers=headers)
    except httpx.TimeoutException:
        return {"ok": False, "error": f"Timed out while verifying your {label} key. Please retry."}
    except httpx.HTTPError:
        return {"ok": False, "error": f"Could not reach {label} to verify your key. Check your connection."}

    if resp.status_code != 200:
        err = _safe_http_error(cfg.provider, resp.status_code)
        return {"ok": False, "error": str(err), "status_code": resp.status_code}

    available_ids: set[str] = set()
    try:
        body = resp.json()
        if cfg.provider == "gemini":
            for m in body.get("models", []):
                name = m.get("name", "")
                if isinstance(name, str) and name:
                    available_ids.add(name.removeprefix("models/"))
        else:
            for m in body.get("data", []):
                mid = m.get("id", "")
                if isinstance(mid, str) and mid:
                    available_ids.add(mid)
    except (ValueError, AttributeError):
        pass

    selected_model = cfg.models[0]
    warning: str | None = None
    if available_ids and selected_model not in available_ids:
        for candidate in cfg.models[1:]:
            if candidate in available_ids:
                selected_model = candidate
                break
        else:
            warning = (
                f"Key is valid, but default model '{selected_model}' was not listed by {label}. "
                f"Set {'GEMINI_MODEL' if cfg.provider == 'gemini' else 'GROQ_MODEL'} if requests fail."
            )

    result: dict[str, Any] = {
        "ok": True,
        "verified": True,
        "provider": cfg.provider,
        "model": selected_model,
        "message": f"{label} API key verified.",
    }
    if warning:
        result["warning"] = warning
    return result


# --------------------------------------------------------------------------- #
# Low-level REST calls with automatic fallback model support
# --------------------------------------------------------------------------- #
async def _post_gemini(
    api_key: str,
    model: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = f"{GEMINI_BASE_URL}/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(LLM_TIMEOUT_SECONDS),
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMError("Gemini took too long to respond.", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise LLMError("Could not reach Gemini. Please check your connection.", retryable=True) from exc

    if resp.status_code != 200:
        raise _safe_http_error("gemini", resp.status_code)

    try:
        data = resp.json()
    except ValueError as exc:
        raise LLMError("Gemini returned an unreadable response.", retryable=True) from exc
    if not isinstance(data, dict):
        raise LLMError("Gemini returned an unexpected response format.", retryable=True)
    return data


async def _post_groq(
    api_key: str,
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(LLM_TIMEOUT_SECONDS),
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMError("Groq took too long to respond.", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise LLMError("Could not reach Groq. Please check your connection.", retryable=True) from exc

    if resp.status_code != 200:
        raise _safe_http_error("groq", resp.status_code)

    try:
        data = resp.json()
    except ValueError as exc:
        raise LLMError("Groq returned an unreadable response.", retryable=True) from exc
    if not isinstance(data, dict):
        raise LLMError("Groq returned an unexpected response format.", retryable=True)
    return data


async def _call_gemini_with_fallback(
    api_key: str,
    cfg: _ProviderConfig,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    last_err: LLMError | None = None
    for model in cfg.models[:MAX_RETRIES_PER_REQUEST]:
        try:
            return await _post_gemini(api_key, model, payload), model
        except LLMError as exc:
            last_err = exc
            if not exc.retryable:
                raise
    raise last_err or LLMError("Gemini request failed.")


async def _call_groq_with_fallback(
    api_key: str,
    cfg: _ProviderConfig,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    last_err: LLMError | None = None
    for model in cfg.models[:MAX_RETRIES_PER_REQUEST]:
        req_payload = {**payload, "model": model}
        try:
            return await _post_groq(api_key, cfg.groq_base_url, req_payload), model
        except LLMError as exc:
            last_err = exc
            if not exc.retryable:
                raise
    raise last_err or LLMError("Groq request failed.")


def _extract_gemini_text(response: dict[str, Any]) -> str:
    candidates = response.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [
        p["text"]
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
    ]
    return "\n".join(texts).strip()


def _extract_groq_text(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content.strip() if isinstance(content, str) else ""


async def _generate_json_reply(
    session: Any,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> str:
    """Single non-tool LLM call requesting JSON output."""
    cfg = _provider_config(session.provider)
    api_key = session.api_key

    if cfg.provider == "gemini":
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": _history_to_gemini_contents(messages),
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
            },
        }
        data, _ = await _call_gemini_with_fallback(api_key, cfg, payload)
        return _extract_gemini_text(data)

    payload = {
        "messages": _history_to_openai_messages(system_prompt, messages),
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }
    data, _ = await _call_groq_with_fallback(api_key, cfg, payload)
    return _extract_groq_text(data)


# --------------------------------------------------------------------------- #
# System prompts for each mode
# --------------------------------------------------------------------------- #
_INTERVIEWER_SYSTEM = """You are the Interviewer Mode of Universal Automation Agent, a friendly non-technical assistant that builds and runs browser-based automations.

Available execution tools (ONLY these exist):
- web_fetch: fetch text/HTML/JSON/XML from a public http(s) URL (private/internal IPs blocked)
- parse_json_or_csv: parse raw JSON or CSV text into structured data
- save_text_file: save UTF-8 text (.txt, .md, .csv, .json, .html, .xml, .log, .yaml, .yml, .tsv) in the session outputs folder
- send_webhook: POST/PUT/PATCH JSON or text to a public http(s) webhook URL (no redirects)

Your job in Interviewer Mode:
- Understand the user's automation goal in simple, jargon-free language.
- Ask at most 1-2 short clarifying questions per turn about missing essentials (exact source URL/data, desired output format or webhook destination, filters/rules).
- Do NOT ask users to paste API keys or webhook secrets into chat.
- Set "ready_to_plan": true as soon as you have enough detail to write a clear Execution Contract (or if the user explicitly asks for a plan/contract).

Respond strictly with a JSON object:
{
  "reply": "Short friendly message or 1-2 clarifying questions",
  "ready_to_plan": false,
  "summary": {
    "goal": "brief goal if known",
    "inputs": [],
    "outputs": []
  }
}"""

_PLANNER_SYSTEM = """You are the Planner Mode (Contract) of Universal Automation Agent.

Available execution tools (ONLY use names from this list):
- web_fetch
- parse_json_or_csv
- save_text_file
- send_webhook

Your job:
- Produce or revise a clear, honest Execution Contract based on the conversation so far.
- If a task requires something outside the 4 tools (e.g. direct Gmail login, cron scheduling, local desktop control), explain the limitation honestly and propose the closest doable alternative (such as saving a file or calling a webhook).
- Never include raw secrets or API keys in the contract. If a secret URL/token is needed (for example a webhook URL), add it to "required_credentials" with a short lowercase key like "webhook_url".

Respond strictly with a JSON object:
{
  "reply": "Friendly summary inviting the user to confirm or request changes",
  "contract": {
    "title": "Short title",
    "goal": "One-sentence goal",
    "steps": [
      {"number": 1, "action": "Plain-English step", "tool": "web_fetch", "details": "brief details"}
    ],
    "inputs": ["list of inputs"],
    "outputs": ["list of outputs"],
    "tools": ["web_fetch", "save_text_file"],
    "required_credentials": [
      {"key": "webhook_url", "label": "Webhook URL", "guide_id": "webhook", "optional": false}
    ],
    "safety_notes": ["brief safety note"]
  }
}"""


def _executor_system(contract: dict[str, Any], available_creds: list[str]) -> str:
    cred_note = (
        f"Available credential placeholders (use exact syntax {{{{cred:NAME}}}} inside tool arguments; "
        f"never invent or print secrets): {', '.join(available_creds)}."
        if available_creds
        else "No external credentials are configured for this run."
    )
    contract_json = json.dumps(contract, ensure_ascii=False, indent=2)
    return (
        "You are the Executor Mode of Universal Automation Agent. "
        "Execute the user-confirmed contract below step by step using the provided tools.\n\n"
        f"{cred_note}\n\n"
        "Rules:\n"
        "- Follow the contract carefully and only call the provided tools.\n"
        "- Stop if a tool fails in a way you cannot recover from, and explain clearly what happened.\n"
        "- When done, write a concise, plain-English summary mentioning any saved filenames/relative_path "
        "and webhook status codes.\n"
        "- Never claim you performed an action unless a tool actually succeeded.\n\n"
        f"CONFIRMED CONTRACT:\n{contract_json}"
    )


# --------------------------------------------------------------------------- #
# Contract normalization
# --------------------------------------------------------------------------- #
def _normalize_contract(raw_contract: Any) -> dict[str, Any]:
    data = raw_contract if isinstance(raw_contract, dict) else {}
    title = str(data.get("title") or "Automation Plan").strip()[:120]
    goal = str(data.get("goal") or "").strip()[:500]

    steps: list[dict[str, Any]] = []
    for idx, step in enumerate(data.get("steps") or [], start=1):
        if isinstance(step, str):
            steps.append({"number": idx, "action": step.strip()[:300], "tool": None, "details": ""})
        elif isinstance(step, dict):
            tool_name = step.get("tool")
            valid_tool = tool_name if isinstance(tool_name, str) and tool_name in TOOL_NAMES else None
            steps.append(
                {
                    "number": idx,
                    "action": str(step.get("action") or f"Step {idx}").strip()[:300],
                    "tool": valid_tool,
                    "details": str(step.get("details") or "").strip()[:300],
                }
            )

    raw_tools = data.get("tools") or []
    tools = [t for t in dict.fromkeys(raw_tools) if isinstance(t, str) and t in TOOL_NAMES]
    for s in steps:
        if s["tool"] and s["tool"] not in tools:
            tools.append(s["tool"])

    inputs = [str(x).strip()[:200] for x in (data.get("inputs") or []) if str(x).strip()][:20]
    outputs = [str(x).strip()[:200] for x in (data.get("outputs") or []) if str(x).strip()][:20]
    safety_notes = [str(x).strip()[:250] for x in (data.get("safety_notes") or []) if str(x).strip()][:10]

    required_credentials: list[dict[str, Any]] = []
    seen_creds: set[str] = set()
    for cred in data.get("required_credentials") or []:
        if not isinstance(cred, dict):
            continue
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(cred.get("key") or "").strip()).strip("_")
        if not key or key in seen_creds:
            continue
        seen_creds.add(key)
        required_credentials.append(
            {
                "key": key[:64],
                "label": str(cred.get("label") or key.replace("_", " ").title()).strip()[:100],
                "guide_id": str(cred.get("guide_id") or key).strip()[:64],
                "optional": bool(cred.get("optional", False)),
            }
        )

    return {
        "title": title,
        "goal": goal,
        "steps": steps,
        "inputs": inputs,
        "outputs": outputs,
        "tools": tools,
        "required_credentials": required_credentials,
        "safety_notes": safety_notes,
        "confirmed": False,
    }


def _format_contract_message(reply: str, contract: dict[str, Any]) -> str:
    lines = [reply.strip()] if reply.strip() else []
    lines.append(f"\n**Plan: {contract['title']}**")
    if contract["goal"]:
        lines.append(contract["goal"])
    if contract["steps"]:
        lines.append("\nSteps:")
        for step in contract["steps"]:
            tool_tag = f" (`{step['tool']}`)" if step.get("tool") else ""
            lines.append(f"{step['number']}. {step['action']}{tool_tag}")
    if contract["required_credentials"]:
        needed = ", ".join(c["label"] for c in contract["required_credentials"] if not c["optional"])
        if needed:
            lines.append(f"\nNeeded before running: {needed}")
    lines.append("\nClick **Confirm** (or reply **confirm**) to run this plan, or tell me what to change.")
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# Mode handlers
# --------------------------------------------------------------------------- #
async def _handle_missing_key(session: Any) -> None:
    _set_mode(session, MODE_GUIDE)
    guide_id = session.provider if session.provider in ("gemini", "groq") else "gemini"
    _emit_guide_payload(session, guide_id, missing=[{"key": "api_key", "label": "LLM API Key"}])
    _emit_message(
        session,
        "Before we start, please add a free **Gemini** (Google AI Studio, no card required) or **Groq** API key "
        "using the API Key setup box. Your key stays only in this server's memory for your session.\n"
        "- Gemini quick start: https://aistudio.google.com/apikey\n"
        "- Groq quick start: https://console.groq.com/keys",
        store=False,
    )


async def _run_planner(session: Any) -> None:
    _set_mode(session, MODE_PLANNER)
    _emit_step(session, 1, "Drafting execution contract", "running")
    planner_messages = list(session.history)
    if not planner_messages or planner_messages[-1].get("role") != "user":
        planner_messages.append(
            {"role": "user", "content": "Draft the Execution Contract JSON based on our conversation."}
        )
    try:
        raw = await _generate_json_reply(session, _PLANNER_SYSTEM, planner_messages)
    except LLMError as exc:
        _emit_step(session, 1, "Drafting execution contract", "error")
        _emit_message(session, f"I couldn't draft the plan right now: {exc}", store=False)
        return

    parsed = _extract_json_object(raw)
    if parsed is None:
        _emit_step(session, 1, "Drafting execution contract", "done")
        _emit_message(session, raw or "I need a bit more detail before drafting the plan.")
        return

    contract = _normalize_contract(parsed.get("contract"))
    session.contract = contract
    session.emit("contract", {"contract": contract})
    session.emit("status", session.public_state())
    _emit_step(session, 1, "Drafting execution contract", "done")

    reply = str(parsed.get("reply") or "Here is the plan I put together:")
    _emit_message(session, _format_contract_message(reply, contract))


async def _run_interviewer(session: Any, text: str) -> None:
    _set_mode(session, MODE_INTERVIEWER)
    if _PLAN_REQUEST_RE.search(text):
        await _run_planner(session)
        return

    _emit_step(session, 1, "Understanding your request", "running")
    try:
        raw = await _generate_json_reply(session, _INTERVIEWER_SYSTEM, session.history)
    except LLMError as exc:
        _emit_step(session, 1, "Understanding your request", "error")
        _emit_message(session, f"I couldn't reach the AI model right now: {exc}", store=False)
        return

    parsed = _extract_json_object(raw)
    if parsed is None:
        _emit_step(session, 1, "Understanding your request", "done")
        _emit_message(session, raw or "Could you tell me a little more about what you want to automate?")
        return

    _emit_step(session, 1, "Understanding your request", "done")
    reply = str(parsed.get("reply") or "").strip()
    ready = bool(parsed.get("ready_to_plan"))

    if ready:
        if reply:
            _emit_message(session, reply)
        await _run_planner(session)
    else:
        _emit_message(session, reply or "What data or website should this automation start from?")


async def _run_guide_turn(session: Any) -> None:
    missing = _missing_credentials(session)
    if not missing and session.contract is not None:
        # All required credentials are now present; invite user to confirm/run.
        _set_mode(session, MODE_PLANNER)
        session.emit("contract", {"contract": session.contract})
        _emit_message(
            session,
            "All required setup items are ready! Click **Confirm** (or reply **confirm**) to run the plan.",
            store=False,
        )
        return

    if not missing:
        _set_mode(session, MODE_INTERVIEWER)
        _emit_message(session, "Your API key is ready. What would you like to automate?", store=False)
        return

    first = missing[0]
    _emit_guide_payload(session, first.get("guide_id", first["key"]), missing=missing)
    labels = ", ".join(item["label"] for item in missing)
    _emit_message(
        session,
        f"Before running this plan, please configure: **{labels}** in the setup panel. "
        "Once saved, click **Confirm** to start execution.",
        store=False,
    )


async def _execute_tool_with_events(
    session: Any,
    step_num: int,
    tool_name: str,
    raw_args: dict[str, Any],
) -> dict[str, Any]:
    _emit_step(session, step_num, f"Running {tool_name}", "running")
    _emit_log(session, f"Calling tool: {tool_name}", level="tool")

    resolved_args, missing_creds = _substitute_credentials(raw_args, session.credentials)
    if missing_creds:
        result = {
            "ok": False,
            "error": f"Missing required credential(s): {', '.join(missing_creds)}.",
        }
        _emit_step(session, step_num, f"Running {tool_name}", "error")
        _emit_log(session, result["error"], level="warning")
        session.emit("tool_result", {"tool": tool_name, "ok": False, "summary": result["error"]})
        return result

    result = await execute_tool(tool_name, resolved_args, session_id=session.id)
    ok = bool(result.get("ok"))
    status = "done" if ok else "error"
    _emit_step(session, step_num, f"Running {tool_name}", status)

    if ok:
        if tool_name == "save_text_file":
            summary = f"Saved {result.get('relative_path')} ({result.get('size_bytes')} bytes)"
        elif tool_name == "web_fetch":
            summary = f"HTTP {result.get('status_code')} ({result.get('bytes_read')} bytes)"
        elif tool_name == "send_webhook":
            summary = f"Webhook HTTP {result.get('status_code')} to {result.get('target')}"
        elif tool_name == "parse_json_or_csv":
            summary = f"Parsed {result.get('format')} data"
        else:
            summary = "Completed"
    else:
        summary = _redact_secrets(str(result.get("error") or "Tool failed"), session)

    _emit_log(session, f"{tool_name}: {summary}", level="tool" if ok else "error")
    session.emit("tool_result", {"tool": tool_name, "ok": ok, "summary": summary})

    # Never echo raw secret values back to the LLM context either.
    sanitized_json = _redact_secrets(json.dumps(result, ensure_ascii=False, default=str), session)
    try:
        return json.loads(sanitized_json)
    except json.JSONDecodeError:
        return {"ok": ok, "summary": summary}


async def _run_gemini_executor(
    session: Any,
    cfg: _ProviderConfig,
    system_prompt: str,
    task_prompt: str,
) -> str:
    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": task_prompt}]}]
    tools_payload = [{"functionDeclarations": _gemini_tool_declarations()}]
    step_num = 0

    for _ in range(MAX_TOOL_ITERATIONS):
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "tools": tools_payload,
            "generationConfig": {"temperature": 0.2},
        }
        data, model_used = await _call_gemini_with_fallback(session.api_key, cfg, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini ({model_used}) returned no response candidates.")

        model_content = candidates[0].get("content") or {"role": "model", "parts": []}
        parts = model_content.get("parts") or []
        # Append the exact model content object to preserve Gemini 3+ thoughtSignature fields.
        contents.append(model_content)

        function_calls = [
            p["functionCall"]
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)
        ]
        if not function_calls:
            return _extract_gemini_text(data) or "Execution finished."

        response_parts: list[dict[str, Any]] = []
        for call in function_calls:
            step_num += 1
            name = str(call.get("name") or "")
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            tool_result = await _execute_tool_with_events(session, step_num, name, args)
            bounded = json.loads(_bound_json_text(tool_result))
            func_response: dict[str, Any] = {"name": name, "response": bounded}
            if "id" in call:
                func_response["id"] = call["id"]
            response_parts.append({"functionResponse": func_response})

        contents.append({"role": "user", "parts": response_parts})

    _emit_log(session, f"Stopped after {MAX_TOOL_ITERATIONS} tool-calling steps (safety limit).", level="warning")
    return f"Stopped after reaching the safety limit of {MAX_TOOL_ITERATIONS} steps. Check the logs above for progress."


async def _run_groq_executor(
    session: Any,
    cfg: _ProviderConfig,
    system_prompt: str,
    task_prompt: str,
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task_prompt},
    ]
    tools_payload = _openai_tools()
    step_num = 0

    for _ in range(MAX_TOOL_ITERATIONS):
        payload: dict[str, Any] = {
            "messages": messages,
            "tools": tools_payload,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        data, model_used = await _call_groq_with_fallback(session.api_key, cfg, payload)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"Groq ({model_used}) returned no response choices.")

        message = choices[0].get("message") or {}
        messages.append(message)

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return _extract_groq_text(data) or "Execution finished."

        for tc in tool_calls:
            step_num += 1
            tc_id = str(tc.get("id") or f"call_{step_num}")
            func = tc.get("function") or {}
            name = str(func.get("name") or "")
            raw_args = func.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed_args = json.loads(raw_args)
                    args = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError:
                    err = {"ok": False, "error": f"Invalid JSON arguments for tool '{name}'."}
                    _emit_log(session, err["error"], level="error")
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(err)})
                    continue
            else:
                args = {}

            tool_result = await _execute_tool_with_events(session, step_num, name, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": _bound_json_text(tool_result),
                }
            )

    _emit_log(session, f"Stopped after {MAX_TOOL_ITERATIONS} tool-calling steps (safety limit).", level="warning")
    return f"Stopped after reaching the safety limit of {MAX_TOOL_ITERATIONS} steps. Check the logs above for progress."


# --------------------------------------------------------------------------- #
# Public agent entry points (wired into backend/main.py)
# --------------------------------------------------------------------------- #
async def run_message(session: Any, text: str) -> None:
    """Process one user chat turn according to the session's current mode."""
    # Never store or forward strings that look like pasted API keys.
    if _LIKELY_KEY_RE.search(text):
        _set_mode(session, MODE_GUIDE)
        _emit_message(
            session,
            "That looks like an API key! For your safety, I did **not** save it in chat history or send it to any AI model. "
            "Please paste API keys only into the secure **API Key** box.",
            store=False,
        )
        return

    if not session.api_key or not session.provider:
        await _handle_missing_key(session)
        return

    _append_history(session, "user", text)
    mode = _get_mode(session)

    if mode == MODE_GUIDE:
        await _run_guide_turn(session)
        return

    if mode == MODE_PLANNER:
        if session.contract is not None and _CONFIRM_WORDS_RE.match(text):
            await run_confirm(session)
            return
        await _run_planner(session)
        return

    if mode == MODE_EXECUTOR:
        _emit_message(session, "A task is currently running. Please wait for it to finish.", store=False)
        return

    await _run_interviewer(session, text)


async def run_confirm(session: Any) -> None:
    """Execute the confirmed contract, entering Guide Mode first if credentials are missing."""
    if not session.api_key or not session.provider:
        await _handle_missing_key(session)
        return

    contract = session.contract
    if not isinstance(contract, dict):
        _set_mode(session, MODE_INTERVIEWER)
        _emit_message(session, "There is no plan waiting for confirmation yet.", store=False)
        return

    missing = _missing_credentials(session)
    if missing:
        _set_mode(session, MODE_GUIDE)
        first = missing[0]
        _emit_guide_payload(session, first.get("guide_id", first["key"]), missing=missing)
        labels = ", ".join(item["label"] for item in missing)
        _emit_message(
            session,
            f"Almost ready! Before running **{contract.get('title', 'this plan')}**, please add: **{labels}**.",
            store=False,
        )
        return

    contract["confirmed"] = True
    _set_mode(session, MODE_EXECUTOR)
    _emit_log(session, f"Starting execution: {contract.get('title', 'Automation Plan')}")

    available_creds = sorted(k for k, v in session.credentials.items() if v)
    system_prompt = _executor_system(contract, available_creds)
    task_prompt = "Execute the confirmed contract now and report the final result."

    try:
        cfg = _provider_config(session.provider)
        if cfg.provider == "gemini":
            final_text = await _run_gemini_executor(session, cfg, system_prompt, task_prompt)
        else:
            final_text = await _run_groq_executor(session, cfg, system_prompt, task_prompt)
        _emit_log(session, "Execution complete.")
        _emit_message(session, final_text)
    except LLMError as exc:
        _emit_log(session, f"Execution stopped: {exc}", level="error")
        _emit_message(session, f"I ran into an error while executing the plan: {exc}", store=False)
    finally:
        session.contract = None
        _set_mode(session, MODE_INTERVIEWER)
