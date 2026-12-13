"""HTTP API for the mobile app (and any other client), on the same services as the website.

Every safety decision (rate limits, the injection guard, per-user data scoping, recording
metrics) happens in the shared modules this file calls, never here, so the website and the app
cannot drift apart. This module only handles HTTP: tokens, request validation and streaming.

Run it with:  uvicorn jarvis.api:create_app_from_env --factory
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any

import groq
import jwt
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from jarvis import __version__
from jarvis.accounts import AccountError, User
from jarvis.assistant import Jarvis, JarvisError
from jarvis.config import ConfigError
from jarvis.pg_memory import PgMemoryStore
from jarvis.providers import API_ERRORS, UnknownModel, describe_api_error
from jarvis.rag import MAX_UPLOAD_BYTES, IngestError, KnowledgeBase
from jarvis.services import Services, load_services
from jarvis.tools import ToolOutcome
from jarvis.voice import VoiceUnavailable, speakable, synthesize, transcribe
from jarvis.webapp import (
    RateLimited,
    build_agent,
    check_rate_limit,
    run_turn,
    usage_summary,
    user_tools,
)

log = logging.getLogger("jarvis.api")

TOKEN_ISSUER = "jarvis"
MIN_SECRET_LENGTH = 32
MAX_MESSAGE_CHARS = 8000
MAX_AUDIO_BYTES = 10 * 1024 * 1024
# Multipart overhead on top of the largest file we accept.
MAX_BODY_BYTES = max(MAX_UPLOAD_BYTES, MAX_AUDIO_BYTES) + 512 * 1024
CONVERSATION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class ApiConfig:
    jwt_secret: str
    token_hours: int = 72
    cors_origins: tuple[str, ...] = ()
    auth_per_minute: int = 10
    max_body_bytes: int = MAX_BODY_BYTES

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiConfig:
        env = os.environ if env is None else env
        secret = env.get("JARVIS_JWT_SECRET", "").strip()
        if len(secret) < MIN_SECRET_LENGTH:
            raise ConfigError(
                f"JARVIS_JWT_SECRET must be set to a random string of at least "
                f'{MIN_SECRET_LENGTH} characters (try: python -c "import secrets; '
                f'print(secrets.token_urlsafe(48))")'
            )
        hours_raw = env.get("JARVIS_TOKEN_HOURS", str(cls.token_hours)).strip()
        try:
            hours = int(hours_raw)
        except ValueError:
            raise ConfigError(f"JARVIS_TOKEN_HOURS must be an integer; got {hours_raw!r}") from None
        if hours <= 0:
            raise ConfigError(f"JARVIS_TOKEN_HOURS must be positive; got {hours}")
        origins = tuple(
            o.strip() for o in env.get("JARVIS_CORS_ORIGINS", "").split(",") if o.strip()
        )
        return cls(jwt_secret=secret, token_hours=hours, cors_origins=origins)


# --------------------------------------------------------------------------- tokens


def issue_token(config: ApiConfig, user: User, now: float | None = None) -> str:
    issued = int(time.time() if now is None else now)
    payload = {
        "sub": str(user.id),
        "name": user.username,
        "iss": TOKEN_ISSUER,
        "iat": issued,
        "exp": issued + config.token_hours * 3600,
    }
    return jwt.encode(payload, config.jwt_secret, algorithm="HS256")


def read_token(config: ApiConfig, token: str) -> User:
    """Return the token's user, or raise jwt.InvalidTokenError (bad signature, expired, ...)."""
    payload = jwt.decode(
        token,
        config.jwt_secret,
        algorithms=["HS256"],  # pinned: never accept "none" or an algorithm the token names
        issuer=TOKEN_ISSUER,
        options={"require": ["exp", "iat", "sub", "iss"]},
    )
    try:
        return User(int(payload["sub"]), str(payload["name"]))
    except (KeyError, ValueError):
        raise jwt.InvalidTokenError("malformed subject") from None


# --------------------------------------------------------------------------- in-memory state


class SlidingWindowLimiter:
    """Per-key request counter for unauthenticated endpoints (sign-up and sign-in by IP)."""

    def __init__(
        self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic
    ):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # bound memory under a flood of distinct keys
                self._hits = {k: v for k, v in self._hits.items() if v}
            return True


@dataclass
class Conversation:
    agent: Jarvis
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_used: float = 0.0


class Conversations:
    """Each user's live agents, keyed by (user id, client conversation id).

    Keying on the user id means one user can never reach another's conversation, whatever id
    they send. History lives in this process only: it is lost on restart, which also means
    this API is meant to run as a single instance (as on a free hosting tier)."""

    def __init__(
        self,
        make_agent: Callable[[int], Jarvis],
        *,
        ttl: float = 30 * 60,
        max_items: int = 500,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.make_agent, self.ttl, self.max_items, self.clock = make_agent, ttl, max_items, clock
        self._items: OrderedDict[tuple[int, str], Conversation] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, user_id: int, conversation_id: str) -> Conversation:
        now = self.clock()
        key = (user_id, conversation_id)
        with self._lock:
            for stale in [k for k, c in self._items.items() if now - c.last_used > self.ttl]:
                if not self._items[stale].lock.locked():
                    del self._items[stale]
            conv = self._items.get(key)
            if conv is None:
                conv = Conversation(self.make_agent(user_id))
                self._items[key] = conv
                while len(self._items) > self.max_items:
                    self._items.popitem(last=False)
            self._items.move_to_end(key)
            conv.last_used = now
            return conv

    def drop(self, user_id: int, conversation_id: str) -> bool:
        with self._lock:
            return self._items.pop((user_id, conversation_id), None) is not None


# --------------------------------------------------------------------------- body size limit


class _BodyTooLarge(BaseException):
    # BaseException on purpose: FastAPI turns any Exception raised while parsing a form into a
    # generic 400, which would hide the 413.
    pass


SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]


class BodyLimit:
    """Reject request bodies over `limit` bytes with 413, counting the bytes actually received,
    and add security headers to every response.

    Checking Content-Length alone is not enough: phones may upload with chunked encoding and no
    length at all, and a client can simply lie. Counting stops a large upload before the
    multipart parser spools it to disk."""

    def __init__(self, app: Any, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.limit):
            await self._reject(send)
            return
        received = 0
        started = False

        async def counted_receive() -> Any:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    raise _BodyTooLarge
            return message

        async def tracked_send(message: Any) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = list(message.get("headers", []))
                names = {name.lower() for name, _ in headers}
                headers += [h for h in SECURITY_HEADERS if h[0] not in names]
                if b"cache-control" not in names:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, counted_receive, tracked_send)
        except _BodyTooLarge:
            if not started:
                await self._reject(send)

    @staticmethod
    async def _reject(send: Any) -> None:
        body = json.dumps({"detail": "Request body is too large."}).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *SECURITY_HEADERS,
        ]
        await send({"type": "http.response.start", "status": 413, "headers": headers})
        await send({"type": "http.response.body", "body": body})


# --------------------------------------------------------------------------- request bodies


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str = Field(default="default", pattern=CONVERSATION_ID.pattern)
    # A key from GET /models; omitted means the server's default model.
    model: str | None = Field(default=None, max_length=200)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    voice: str = Field(default="troy", pattern=r"^[a-z]{2,20}$")


# --------------------------------------------------------------------------- app


def create_app(services: Services, config: ApiConfig) -> FastAPI:
    app = FastAPI(title="JARVIS API", version=__version__)
    bearer = Depends(HTTPBearer(auto_error=False))
    auth_limiter = SlidingWindowLimiter(config.auth_per_minute)

    def make_agent(user_id: int) -> Jarvis:
        tools = user_tools(services.db, user_id, services.embed, services.guard)
        return build_agent(services.client, services.settings, tools)

    conversations = Conversations(make_agent)
    app.state.conversations = conversations

    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(config.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    # Added last, so it is the outermost middleware and sees every request first.
    app.add_middleware(BodyLimit, limit=config.max_body_bytes)

    def current_user(
        creds: HTTPAuthorizationCredentials | None = bearer,
    ) -> User:
        if creds is None or creds.scheme.lower() != "bearer":
            raise HTTPException(401, "Sign in first.", headers={"WWW-Authenticate": "Bearer"})
        try:
            return read_token(config, creds.credentials)
        except jwt.InvalidTokenError:
            raise HTTPException(
                401,
                "Your session has expired. Sign in again.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    # Dependencies are passed as defaults, not through an Annotated alias: with postponed
    # annotations FastAPI resolves hints in module globals, where these closures do not exist.
    signed_in = Depends(current_user)

    def throttle_auth(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        if not auth_limiter.allow(client):
            raise HTTPException(429, "Too many attempts. Wait a minute and try again.")

    def rate_limited(user: User) -> None:
        try:
            check_rate_limit(services.db, user.id, services.web)
        except RateLimited as exc:
            raise HTTPException(429, str(exc)) from None

    # ---------------------------------------------------------------- health and auth

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/auth/signup", dependencies=[Depends(throttle_auth)])
    def signup(body: Credentials) -> dict[str, str]:
        try:
            user = services.accounts.sign_up(body.username, body.password)
        except AccountError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"token": issue_token(config, user), "username": user.username}

    @app.post("/auth/login", dependencies=[Depends(throttle_auth)])
    def login(body: Credentials) -> dict[str, str]:
        try:
            user = services.accounts.sign_in(body.username, body.password)
        except AccountError as exc:
            raise HTTPException(401, str(exc)) from None
        return {"token": issue_token(config, user), "username": user.username}

    @app.get("/models")
    def models(user: User = signed_in) -> list[dict[str, Any]]:
        catalog = services.models()
        return [
            {**asdict(c), "key": c.key, "default": c.key == catalog.default.key}
            for c in catalog.choices()
        ]

    @app.get("/me")
    def me(user: User = signed_in) -> dict[str, Any]:
        return {"id": user.id, "username": user.username, "model": services.settings.model}

    # ---------------------------------------------------------------- chat

    @app.post("/chat")
    def chat(body: ChatRequest, user: User = signed_in) -> StreamingResponse:
        """Stream one turn as server-sent events: status, text deltas, tool steps, then a final
        done / blocked / error event."""
        rate_limited(user)
        try:
            choice = services.models().resolve(body.model)
            services.client_for(choice.provider)
        except (UnknownModel, ConfigError) as exc:
            raise HTTPException(422, str(exc)) from None
        conv = conversations.get(user.id, body.conversation_id)
        if not conv.lock.acquire(blocking=False):
            raise HTTPException(409, "Still answering your previous message.")

        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def on_text(text: str) -> None:
            events.put({"type": "text", "text": text})

        def on_tool(name: str, raw: object, outcome: ToolOutcome) -> None:
            detail = outcome.content.splitlines()[0][:140] if outcome.content else ""
            events.put({"type": "tool", "name": name, "detail": detail, "ok": not outcome.is_error})

        def work() -> None:
            agent = conv.agent
            services.point_agent(agent, choice)
            agent.on_text, agent.on_tool = on_text, on_tool
            try:
                events.put({"type": "status", "stage": "guard"})
                outcome = run_turn(
                    agent,
                    services.db,
                    user.id,
                    body.message,
                    config=services.web,
                    guard=services.guard,
                    conversation_id=body.conversation_id,
                    cost=choice.cost,
                )
                if outcome.blocked:
                    events.put({"type": "blocked", "score": outcome.guard_score})
                else:
                    reply = outcome.reply
                    assert reply is not None
                    events.put(
                        {
                            "type": "done",
                            "text": reply.text,
                            "latency_ms": outcome.latency_ms,
                            "tokens": reply.prompt_tokens + reply.completion_tokens,
                            "tool_calls": reply.tool_calls,
                            "refused": reply.refused,
                            "model": choice.key,
                            "cost_usd": choice.cost(reply.prompt_tokens, reply.completion_tokens),
                        }
                    )
            except RateLimited as exc:
                events.put({"type": "error", "message": str(exc)})
            except API_ERRORS as exc:
                events.put({"type": "error", "message": describe_api_error(exc)})
            except JarvisError as exc:
                events.put({"type": "error", "message": f"I couldn't complete that: {exc}"})
            except Exception:  # pragma: no cover - last resort; details go to the log only
                log.exception("chat turn failed")
                events.put({"type": "error", "message": "Something went wrong on our side."})
            finally:
                agent.on_text = lambda _text: None
                agent.on_tool = lambda _name, _input, _outcome: None
                conv.lock.release()
                events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream() -> Iterator[str]:
            while (event := events.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.delete("/chat/{conversation_id}")
    def clear_chat(conversation_id: str, user: User = signed_in) -> dict[str, bool]:
        if not CONVERSATION_ID.match(conversation_id):
            raise HTTPException(422, "Invalid conversation id.")
        return {"cleared": conversations.drop(user.id, conversation_id)}

    # ---------------------------------------------------------------- knowledge base

    def knowledge(user: User) -> KnowledgeBase:
        return KnowledgeBase(services.db, user.id, services.embed)

    @app.get("/documents")
    def list_documents(user: User = signed_in) -> list[dict[str, Any]]:
        return [
            {
                "id": d.id,
                "filename": d.filename,
                "pages": d.pages,
                "chunks": d.chunks,
                "created_at": d.created_at.isoformat(),
            }
            for d in knowledge(user).documents()
        ]

    @app.post("/documents", status_code=201)
    def upload_document(
        file: Annotated[UploadFile, File()], user: User = signed_in
    ) -> dict[str, Any]:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        try:
            result = knowledge(user).ingest(file.filename or "upload", data)
        except IngestError as exc:
            raise HTTPException(400, str(exc)) from None
        return asdict(result)

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: int, user: User = signed_in) -> dict[str, bool]:
        if not knowledge(user).delete(document_id):
            raise HTTPException(404, "No such document.")
        return {"deleted": True}

    # ---------------------------------------------------------------- memory

    def memory(user: User) -> PgMemoryStore:
        return PgMemoryStore(services.db, user.id, services.embed)

    @app.get("/notes")
    def list_notes(user: User = signed_in) -> list[dict[str, str]]:
        return [asdict(n) for n in memory(user).all()]

    @app.delete("/notes/{note_id}")
    def delete_note(note_id: str, user: User = signed_in) -> dict[str, bool]:
        if not memory(user).delete(note_id):
            raise HTTPException(404, "No such note.")
        return {"deleted": True}

    # ---------------------------------------------------------------- voice

    @app.post("/voice/transcribe")
    def voice_transcribe(
        file: Annotated[UploadFile, File()], user: User = signed_in
    ) -> dict[str, str]:
        rate_limited(user)
        audio = file.file.read(MAX_AUDIO_BYTES + 1)
        if not audio:
            raise HTTPException(400, "The recording is empty.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "The recording is too long.")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "speech.m4a")[-64:]
        try:
            return {"text": transcribe(services.client, audio, name)}
        except groq.GroqError as exc:
            raise HTTPException(502, describe_api_error(exc)) from None

    @app.post("/voice/speak")
    def voice_speak(body: SpeakRequest, user: User = signed_in) -> Response:
        rate_limited(user)
        try:
            audio = synthesize(services.client, speakable(body.text), body.voice)
        except VoiceUnavailable as exc:
            # The app falls back to on-device speech when server voices are unavailable.
            raise HTTPException(503, str(exc)) from None
        return Response(audio, media_type="audio/wav")

    # ---------------------------------------------------------------- insights

    @app.get("/metrics")
    def metrics(user: User = signed_in) -> dict[str, Any]:
        return asdict(usage_summary(services.db.interactions(user.id)))

    @app.get("/evals")
    def evals(user: User = signed_in) -> list[dict[str, Any]]:
        return [
            {**asdict(r), "created_at": r.created_at.isoformat() if r.created_at else None}
            for r in services.db.eval_results(user.id)
        ]

    return app


def create_app_from_env() -> FastAPI:  # pragma: no cover - wiring for uvicorn
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    logging.basicConfig(level=logging.INFO)
    return create_app(load_services(), ApiConfig.from_env())
