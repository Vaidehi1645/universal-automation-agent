"""Universal Automation Agent: FastAPI app, session handling and SSE streaming.

Run from the project root:
    python -m backend.main

Sessions (including API keys) live only in this process's memory, so run
exactly ONE worker process.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Coroutine, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, SecretStr, field_validator

from backend.agent import (
    load_guides,
    run_confirm as agent_run_confirm,
    run_message as agent_run_message,
    set_credential as agent_set_credential,
    verify_api_key,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("agent")

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

COOKIE_NAME = "agent_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"  # "true" behind HTTPS
SESSION_TTL_SECONDS = 60 * 60
CLEANUP_INTERVAL_SECONDS = 60
MAX_SESSIONS = 500
EVENT_HISTORY_SIZE = 500
SUBSCRIBER_QUEUE_SIZE = 1000
MAX_STREAMS_PER_SESSION = 5
HEARTBEAT_SECONDS = 15


class Mode(str, Enum):
    INTERVIEWER = "interviewer"
    PLANNER = "planner"
    GUIDE = "guide"
    EXECUTOR = "executor"


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
@dataclass(eq=False)
class Session:
    id: str
    mode: Mode = Mode.INTERVIEWER
    provider: str | None = None
    # repr=False keeps secrets out of logs and tracebacks that print the object.
    api_key: str | None = field(default=None, repr=False)
    key_verified: bool = False
    credentials: dict[str, str] = field(default_factory=dict, repr=False)
    history: list[dict[str, str]] = field(default_factory=list, repr=False)
    contract: dict[str, Any] | None = None
    busy: bool = False
    task: asyncio.Task | None = field(default=None, repr=False)
    last_seen: float = field(default_factory=time.monotonic)
    last_event_id: int = 0
    events: deque = field(default_factory=lambda: deque(maxlen=EVENT_HISTORY_SIZE), repr=False)
    subscribers: set[asyncio.Queue] = field(default_factory=set, repr=False)

    def emit(self, event: str, data: dict[str, Any]) -> None:
        """Record an event and push it to every open stream. Never blocks."""
        self.last_event_id += 1
        payload = json.dumps(data, ensure_ascii=False, default=str)
        item = (self.last_event_id, event, payload)
        self.events.append(item)
        for queue in list(self.subscribers):
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                # Slow client: drop the stream. The browser reconnects with
                # Last-Event-ID and replays what it missed.
                self.subscribers.discard(queue)
                _close_queue(queue)

    def public_state(self) -> dict[str, Any]:
        """Everything the browser may see. Never includes secrets."""
        return {
            "mode": self.mode.value,
            "provider": self.provider,
            "has_api_key": self.api_key is not None,
            "key_verified": self.key_verified,
            "credential_keys": sorted(k for k, v in self.credentials.items() if v),
            "contract": self.contract,
            "busy": self.busy,
        }

    def close(self) -> None:
        """Cancel work, end all streams and wipe secrets."""
        if self.task and not self.task.done():
            self.task.cancel()
        for queue in list(self.subscribers):
            _close_queue(queue)
        self.subscribers.clear()
        self.api_key = None
        self.key_verified = False
        self.credentials.clear()
        self.history.clear()
        self.events.clear()


def _close_queue(queue: asyncio.Queue) -> None:
    """Empty a subscriber queue and put the end-of-stream marker (None) on it."""
    while not queue.empty():
        queue.get_nowait()
    queue.put_nowait(None)


class SessionStore:
    """In-memory store. Safe without locks: all access is on one event loop."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def create(self) -> Session:
        self.purge_expired()
        if len(self._sessions) >= MAX_SESSIONS:
            raise HTTPException(503, "The server is at capacity. Please try again in a few minutes.")
        session = Session(id=secrets.token_urlsafe(32))
        self._sessions[session.id] = session
        return session

    def get(self, session_id: str | None) -> Session | None:
        session = self._sessions.get(session_id or "")
        if session is None:
            return None
        if self._expired(session):
            self.delete(session.id)
            return None
        session.last_seen = time.monotonic()
        return session

    def delete(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session:
            session.close()

    def purge_expired(self) -> None:
        for session in list(self._sessions.values()):
            if self._expired(session):
                self.delete(session.id)

    def close_streams(self) -> None:
        for session in self._sessions.values():
            for queue in list(session.subscribers):
                _close_queue(queue)

    def close_all(self) -> None:
        for session_id in list(self._sessions):
            self.delete(session_id)

    @staticmethod
    def _expired(session: Session) -> bool:
        return not session.busy and time.monotonic() - session.last_seen > SESSION_TTL_SECONDS


store = SessionStore()


# --------------------------------------------------------------------------- #
# App setup and error handling
# --------------------------------------------------------------------------- #
async def _cleanup_loop() -> None:
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        try:
            store.purge_expired()
        except Exception:
            log.exception("Session cleanup failed")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    cleaner = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        cleaner.cancel()
        with suppress(asyncio.CancelledError):
            await cleaner
        store.close_all()


app = FastAPI(title="Universal Automation Agent", version="0.1.0", lifespan=lifespan)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"ok": False, "error": message})


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return _error(exc.status_code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Report field names and reasons only. FastAPI's default response echoes
    # the submitted input back, which could include an API key.
    problems = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
    )
    return _error(422, f"Invalid request. {problems}")


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("Unhandled %s on %s", type(exc).__name__, request.url.path)
    return _error(500, "Something went wrong on the server. Please try again.")


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #
def same_origin(request: Request) -> None:
    """Reject state-changing requests sent by other websites."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Cross-site request blocked.")


def current_session(request: Request) -> Session:
    session = store.get(request.cookies.get(COOKIE_NAME))
    if session is None:
        raise HTTPException(401, "Your session has expired. Please reload the page.")
    return session


# --------------------------------------------------------------------------- #
# Agent hooks (connected to backend/agent.py)
# --------------------------------------------------------------------------- #
async def run_message(session: Session, text: str) -> None:
    """Process one user turn through the 4-mode state machine."""
    await agent_run_message(session, text)


async def run_confirm(session: Session) -> None:
    """Execute the confirmed contract (or enter Guide Mode if setup is incomplete)."""
    await agent_run_confirm(session)


def start_job(session: Session, job: Coroutine[Any, Any, None]) -> None:
    """Run one agent turn in the background; report any failure to the UI."""
    session.busy = True

    async def guarded() -> None:
        try:
            session.emit("status", session.public_state())
            await job
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Exception text can contain request URLs or keys: log the type only.
            log.error("Agent job failed: %s", type(exc).__name__)
            session.mode = Mode.INTERVIEWER
            session.emit("agent_error", {"message": "The agent hit an unexpected problem. Please try again."})
        finally:
            session.busy = False
            session.last_seen = time.monotonic()
            session.emit("status", session.public_state())

    session.task = asyncio.create_task(guarded())


def ensure_idle(session: Session) -> None:
    if session.busy:
        raise HTTPException(409, "The agent is still working. Please wait for it to finish.")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
class KeyIn(BaseModel):
    provider: Literal["gemini", "groq"]
    api_key: SecretStr = Field(min_length=10, max_length=300)


class CredentialIn(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    value: SecretStr = Field(min_length=1, max_length=4000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty")
        return value.strip()


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/api/guides")
async def guides() -> dict[str, Any]:
    """Return setup guides for Guide Mode (zero-tab-switching setup)."""
    return {"ok": True, "guides": load_guides()}


@app.post("/api/session", dependencies=[Depends(same_origin)])
async def open_session(request: Request, response: Response) -> dict[str, Any]:
    """Resume the session in the cookie, or create a new one."""
    session = store.get(request.cookies.get(COOKIE_NAME))
    if session is None:
        session = store.create()
        response.set_cookie(
            COOKIE_NAME, session.id, httponly=True, samesite="strict", secure=COOKIE_SECURE, path="/"
        )
    return {"ok": True, **session.public_state()}


@app.delete("/api/session", dependencies=[Depends(same_origin)])
async def end_session(response: Response, session: Session = Depends(current_session)) -> dict[str, Any]:
    store.delete(session.id)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@app.post("/api/key", dependencies=[Depends(same_origin)])
async def set_key(body: KeyIn, session: Session = Depends(current_session)) -> dict[str, Any]:
    """Verify the user's LLM API key live, then store it in session memory only."""
    ensure_idle(session)
    key = body.api_key.get_secret_value().strip()
    if len(key) < 10 or not key.isascii() or any(c.isspace() for c in key):
        raise HTTPException(422, "That does not look like an API key. Copy it again and retry.")

    verification = await verify_api_key(body.provider, key)
    if not verification.get("ok"):
        status_code = verification.get("status_code")
        if status_code in (401, 403):
            http_status = 401
        elif status_code == 429:
            http_status = 429
        else:
            http_status = 502
        raise HTTPException(http_status, verification.get("error", "API key verification failed."))

    # Re-check session lifecycle after the network call.
    if store.get(session.id) is not session:
        raise HTTPException(401, "Your session has expired. Please reload the page.")
    ensure_idle(session)

    session.provider = body.provider
    session.api_key = key
    session.key_verified = True
    session.emit("status", session.public_state())
    session.emit("log", {"level": "info", "text": verification.get("message", "API key verified.")})

    response_payload: dict[str, Any] = {
        "ok": True,
        "verified": True,
        "model": verification.get("model"),
        **session.public_state(),
    }
    if verification.get("warning"):
        response_payload["warning"] = verification["warning"]
    return response_payload


@app.post("/api/credential", dependencies=[Depends(same_origin)])
async def save_credential(body: CredentialIn, session: Session = Depends(current_session)) -> dict[str, Any]:
    """Save an automation credential (such as a webhook URL) in session memory."""
    ensure_idle(session)
    result = agent_set_credential(session, body.key, body.value.get_secret_value())
    if not result.get("ok"):
        raise HTTPException(422, result.get("error", "Invalid credential."))
    session.emit("status", session.public_state())
    session.emit("log", {"level": "info", "text": f"Saved credential: {result['key']}"})
    return result


@app.post("/api/chat", status_code=202, dependencies=[Depends(same_origin)])
async def chat(body: ChatIn, session: Session = Depends(current_session)) -> dict[str, Any]:
    ensure_idle(session)
    start_job(session, run_message(session, body.message))
    return {"ok": True}


@app.post("/api/confirm", status_code=202, dependencies=[Depends(same_origin)])
async def confirm(session: Session = Depends(current_session)) -> dict[str, Any]:
    ensure_idle(session)
    if session.contract is None:
        raise HTTPException(409, "There is no plan waiting for confirmation.")
    start_job(session, run_confirm(session))
    return {"ok": True}


def _sse(event_id: int, event: str, payload: str) -> str:
    return f"id: {event_id}\nevent: {event}\ndata: {payload}\n\n"


@app.get("/api/events")
async def events(request: Request, session: Session = Depends(current_session)) -> StreamingResponse:
    """Server-Sent Events stream of everything the agent does in this session."""
    if len(session.subscribers) >= MAX_STREAMS_PER_SESSION:
        # Cap open streams so one session cannot exhaust server connections.
        raise HTTPException(429, "Too many open tabs for this session. Close one and reload.")

    try:
        last_seen_id = int(request.headers.get("last-event-id", "0"))
    except ValueError:
        last_seen_id = 0
    if last_seen_id > session.last_event_id:  # id left over from an older session
        last_seen_id = 0

    async def stream() -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        # No await between snapshot and subscribe, so no event is lost or doubled.
        backlog = [item for item in session.events if item[0] > last_seen_id]
        session.subscribers.add(queue)
        try:
            yield "retry: 3000\n\n"
            for item in backlog:
                yield _sse(*item)
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield _sse(*item)
        finally:
            session.subscribers.discard(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/", include_in_schema=False)
async def index() -> Response:
    if FRONTEND_INDEX.is_file():
        return FileResponse(FRONTEND_INDEX)
    return HTMLResponse("<h1>Backend is running</h1><p>The UI arrives in Phase 4.</p>")


if __name__ == "__main__":
    import uvicorn

    class Server(uvicorn.Server):
        """Ends SSE streams on Ctrl+C; they would otherwise block shutdown."""

        async def startup(self, sockets=None) -> None:
            self.loop = asyncio.get_running_loop()
            await super().startup(sockets)

        def handle_exit(self, sig, frame) -> None:
            loop = getattr(self, "loop", None)
            if loop:
                loop.call_soon_threadsafe(store.close_streams)
            super().handle_exit(sig, frame)

    server = Server(
        uvicorn.Config(
            app,
            host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "8000")),
            timeout_graceful_shutdown=3,  # safety net for any other slow connection
        )
    )
    with suppress(KeyboardInterrupt):  # uvicorn re-raises Ctrl+C on exit
        server.run()
