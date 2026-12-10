import json
import os
import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Optional

import httpx
from sqlalchemy import Column, Float, MetaData, PrimaryKeyConstraint, String, Table, create_engine, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=False)

GROQ_API_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_CHAT_COMPLETIONS_URL = f"{GROQ_API_BASE_URL}/chat/completions"
logger = logging.getLogger(__name__)


class GroqUnavailable(Exception):
    pass


class GroqRequestCancelled(Exception):
    pass


class GroqCancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._close_stream: Optional[Callable[[], None]] = None

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            close_stream = self._close_stream
            self._close_stream = None
        if close_stream:
            close_stream()

    def attach_stream(self, close_stream: Callable[[], None]) -> None:
        with self._lock:
            if self.cancelled:
                close_now = True
            else:
                self._close_stream = close_stream
                close_now = False
        if close_now:
            close_stream()

    def detach_stream(self) -> None:
        with self._lock:
            self._close_stream = None


DEFAULT_FALLBACK_MODELS = (
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
)
QUARANTINE_DURATION = timedelta(hours=24)
TRANSIENT_RETRIES = 2
REQUEST_DEADLINE_SECONDS = 30.0


class InMemoryGroqStateStore:
    def __init__(self) -> None:
        self._quarantines: dict[str, tuple[datetime, str]] = {}
        self._cooldowns: dict[tuple[str, str], datetime] = {}

    def refresh(self) -> bool:
        return True

    def quarantine(self, key_name: str, until: datetime, reason_code: str) -> None:
        self._quarantines[key_name] = (until, reason_code)

    def quarantines(self) -> dict[str, tuple[datetime, str]]:
        return dict(self._quarantines)

    def cooldown(self, scope: str, model: str) -> Optional[datetime]:
        return self._cooldowns.get((scope, model))

    def set_cooldown(self, scope: str, model: str, until: datetime) -> None:
        self._cooldowns[(scope, model)] = until


class GroqDatabaseStateStore(InMemoryGroqStateStore):
    """Persists only key slot names and non-secret cooldown metadata."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        super().__init__()
        url = database_url or os.getenv("DATABASE_URL", "sqlite:///./aiera.db")
        self._engine = create_engine(
            url,
            connect_args={"check_same_thread": False} if url.startswith("sqlite") else {},
            pool_pre_ping=True,
        )
        metadata = MetaData()
        self._quarantine_table = Table(
            "groq_key_quarantine",
            metadata,
            Column("env_var_name", String(128), primary_key=True),
            Column("quarantined_until", String(64), nullable=False),
            Column("reason_code", String(64), nullable=False),
        )
        self._cooldown_table = Table(
            "groq_rate_limit_cooldown",
            metadata,
            Column("scope_key", String(256), nullable=False),
            Column("model", String(256), nullable=False),
            Column("cooldown_until", Float, nullable=False),
            PrimaryKeyConstraint("scope_key", "model"),
        )
        self._metadata = metadata
        self._schema_ready = False
        self._has_loaded_state = False
        self._lock = threading.RLock()

    def close(self) -> None:
        self._engine.dispose()

    def refresh(self) -> bool:
        with self._lock:
            try:
                if not self._schema_ready:
                    self._metadata.create_all(self._engine)
                    self._schema_ready = True
                with self._engine.connect() as connection:
                    quarantine_rows = connection.execute(select(self._quarantine_table)).mappings().all()
                    cooldown_rows = connection.execute(select(self._cooldown_table)).mappings().all()
                for row in quarantine_rows:
                    key_name = row["env_var_name"]
                    if not re.fullmatch(r"GROQ_API_KEY_\d+", key_name):
                        continue
                    reason_code = row["reason_code"]
                    if not re.fullmatch(
                        r"(organization_restricted|account_suspended|invalid_api_key|permission_denied|auth_http_\d{3})",
                        reason_code,
                    ):
                        continue
                    try:
                        until = datetime.fromisoformat(row["quarantined_until"])
                    except (TypeError, ValueError):
                        continue
                    if until.tzinfo is None:
                        until = until.replace(tzinfo=timezone.utc)
                    existing = self._quarantines.get(key_name)
                    if existing is None or existing[0] < until:
                        self._quarantines[key_name] = (until, reason_code)
                for row in cooldown_rows:
                    cooldown_until = datetime.fromtimestamp(row["cooldown_until"], timezone.utc)
                    identity = (row["scope_key"], row["model"])
                    existing = self._cooldowns.get(identity)
                    if existing is None or existing < cooldown_until:
                        self._cooldowns[identity] = cooldown_until
                self._has_loaded_state = True
                return True
            except SQLAlchemyError as error:
                logger.warning(
                    "Groq shared state store unavailable; cached_state_available=%s error_type=%s",
                    self._has_loaded_state,
                    type(error).__name__,
                )
                return self._has_loaded_state

    def quarantine(self, key_name: str, until: datetime, reason_code: str) -> None:
        with self._lock:
            super().quarantine(key_name, until, reason_code)
            self._write_row(
                self._quarantine_table,
                {"env_var_name": key_name},
                {"quarantined_until": until.isoformat(), "reason_code": reason_code},
            )

    def set_cooldown(self, scope: str, model: str, until: datetime) -> None:
        with self._lock:
            super().set_cooldown(scope, model, until)
            self._write_row(
                self._cooldown_table,
                {"scope_key": scope, "model": model},
                {"cooldown_until": until.timestamp()},
            )

    def _write_row(self, table: Table, identity: dict[str, str], values: dict[str, object]) -> None:
        try:
            with self._engine.begin() as connection:
                result = connection.execute(update(table).where(
                    *[table.c[column] == value for column, value in identity.items()]
                ).values(**values))
                if result.rowcount == 0:
                    connection.execute(table.insert().values(**identity, **values))
        except IntegrityError:
            try:
                with self._engine.begin() as connection:
                    connection.execute(update(table).where(
                        *[table.c[column] == value for column, value in identity.items()]
                    ).values(**values))
            except SQLAlchemyError as error:
                logger.warning("Groq state update deferred to cache error_type=%s", type(error).__name__)
        except SQLAlchemyError as error:
            logger.warning("Groq state update deferred to cache error_type=%s", type(error).__name__)


class GroqKeyPool:
    def __init__(self, state_store: Optional[InMemoryGroqStateStore] = None) -> None:
        configured_keys = []
        for name, value in os.environ.items():
            match = re.fullmatch(r"GROQ_API_KEY_(\d+)", name)
            if match and value.strip():
                configured_keys.append((int(match.group(1)), name, value.strip()))
        configured_keys.sort(key=lambda item: (item[0], item[1]))
        self._key_slots = [slot for slot, _, _ in configured_keys]
        self._key_names = [name for _, name, _ in configured_keys]
        self._keys = [key for _, _, key in configured_keys]
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        configured_models = os.getenv("GROQ_FALLBACK_MODELS")
        fallback_models = (
            [model.strip() for model in configured_models.split(",") if model.strip()]
            if configured_models is not None
            else list(DEFAULT_FALLBACK_MODELS)
        )
        self.models = list(dict.fromkeys([self.model, *fallback_models]))
        self._state_store = state_store or GroqDatabaseStateStore()
        self._cursor = 0
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self._keys)

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 220,
        response_format: Optional[dict[str, str]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        cancellation_token: Optional[GroqCancellationToken] = None,
    ) -> tuple[str, int]:
        if cancellation_token and cancellation_token.cancelled:
            raise GroqRequestCancelled()
        if not self._keys:
            raise GroqUnavailable("No Groq keys are configured")
        if not self._state_store.refresh():
            raise GroqUnavailable(
                "Groq shared key state is unavailable; restore DATABASE_URL connectivity before retrying."
            )

        with self._lock:
            start = self._cursor
        deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS
        last_error = ""
        for model in self.models:
            model_rate_limited = False
            oversized_model = False
            for offset in range(len(self._keys)):
                index = (start + offset) % len(self._keys)
                key_name = self._key_names[index]
                quarantine = self._state_store.quarantines().get(key_name)
                if quarantine and quarantine[0] > datetime.now(timezone.utc):
                    continue
                scope = self._rate_limit_scope(index)
                cooldown = self._state_store.cooldown(scope, model)
                if cooldown and cooldown > datetime.now(timezone.utc):
                    continue
                outcome, content, status, error_text = self._try_key_model(
                    index,
                    model,
                    messages,
                    max_tokens,
                    response_format,
                    stream_callback,
                    cancellation_token,
                    deadline,
                )
                if outcome == "success":
                    with self._lock:
                        self._cursor = (index + 1) % len(self._keys)
                    return content, self._key_slots[index]
                if outcome == "auth":
                    reason_code = self._auth_reason_code(status, error_text)
                    self._state_store.quarantine(
                        key_name,
                        datetime.now(timezone.utc) + QUARANTINE_DURATION,
                        reason_code,
                    )
                    last_error = "Groq rejected a configured key for authorization."
                    continue
                if outcome == "rate_limit":
                    retry_after = status
                    cooldown_until = datetime.now(timezone.utc) + timedelta(seconds=retry_after)
                    self._state_store.set_cooldown(scope, model, cooldown_until)
                    last_error = error_text
                    if scope.startswith("bucket:"):
                        model_rate_limited = True
                elif outcome == "oversized":
                    last_error = error_text
                    oversized_model = True
                    break
                elif outcome == "model_unavailable":
                    last_error = error_text
                    break
                elif outcome == "transient":
                    last_error = error_text
                elif outcome == "fatal":
                    raise GroqUnavailable(error_text)
            if model_rate_limited or oversized_model:
                continue
            if time.monotonic() >= deadline:
                break

        if not self._has_eligible_key_model_pair():
            raise GroqUnavailable(self._pool_exhaustion_message())
        if last_error:
            raise GroqUnavailable(last_error)
        raise GroqUnavailable(self._pool_exhaustion_message())

    def _has_eligible_key_model_pair(self) -> bool:
        now = datetime.now(timezone.utc)
        quarantines = self._state_store.quarantines()
        for model in self.models:
            for index, key_name in enumerate(self._key_names):
                quarantine = quarantines.get(key_name)
                if quarantine and quarantine[0] > now:
                    continue
                cooldown = self._state_store.cooldown(self._rate_limit_scope(index), model)
                if cooldown is None or cooldown <= now:
                    return True
        return False

    def _try_key_model(
        self,
        index: int,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        response_format: Optional[dict[str, str]],
        stream_callback: Optional[Callable[[str], None]],
        cancellation_token: Optional[GroqCancellationToken],
        deadline: float,
    ) -> tuple[str, str, int, str]:
        key_name = self._key_names[index]
        key = self._keys[index]
        token_budget = max_tokens
        for oversized_attempt in range(2):
            retries = 0
            while retries <= TRANSIENT_RETRIES and time.monotonic() < deadline:
                if cancellation_token and cancellation_token.cancelled:
                    raise GroqRequestCancelled()
                timeout = max(0.1, min(20.0, deadline - time.monotonic()))
                payload = {
                    "model": model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_completion_tokens": token_budget,
                    **({"reasoning_effort": "low"} if model.startswith("openai/gpt-oss-") else {}),
                    **({"response_format": response_format} if response_format else {}),
                    **({"stream": True} if stream_callback else {}),
                }
                streamed_any = False
                try:
                    if stream_callback:
                        with httpx.stream(
                            "POST",
                            GROQ_CHAT_COMPLETIONS_URL,
                            headers={"Authorization": f"Bearer {key}"},
                            json=payload,
                            timeout=timeout,
                        ) as response:
                            if cancellation_token:
                                cancellation_token.attach_stream(response.close)
                            try:
                                if cancellation_token and cancellation_token.cancelled:
                                    raise GroqRequestCancelled()
                                if response.status_code == 200:
                                    parts = []
                                    for line in response.iter_lines():
                                        if cancellation_token and cancellation_token.cancelled:
                                            raise GroqRequestCancelled()
                                        if not line.startswith("data:"):
                                            continue
                                        event_data = line[5:].strip()
                                        if event_data == "[DONE]":
                                            break
                                        try:
                                            delta = json.loads(event_data)["choices"][0]["delta"].get("content")
                                        except (KeyError, IndexError, TypeError, ValueError):
                                            continue
                                        if isinstance(delta, str) and delta:
                                            parts.append(delta)
                                            stream_callback(delta)
                                            streamed_any = True
                                    if cancellation_token and cancellation_token.cancelled:
                                        raise GroqRequestCancelled()
                                    content = "".join(parts).strip()
                                    if content:
                                        return "success", content, 200, ""
                                    if streamed_any:
                                        stream_callback("")
                                    return "fatal", "", 200, "Groq returned an empty completion."
                                response.read()
                            finally:
                                if cancellation_token:
                                    cancellation_token.detach_stream()
                    else:
                        response = httpx.post(
                            GROQ_CHAT_COMPLETIONS_URL,
                            headers={"Authorization": f"Bearer {key}"},
                            json=payload,
                            timeout=timeout,
                        )
                except GroqRequestCancelled:
                    raise
                except (httpx.RequestError, httpx.StreamError) as error:
                    if cancellation_token and cancellation_token.cancelled:
                        raise GroqRequestCancelled() from error
                    if streamed_any and stream_callback:
                        stream_callback("")
                    logger.warning(
                        "Groq request failed model=%s error_type=%s key_name=%s",
                        model,
                        type(error).__name__,
                        key_name,
                    )
                    retries += 1
                    if retries > TRANSIENT_RETRIES:
                        return "transient", "", 0, f"Groq network request failed ({type(error).__name__})."
                    time.sleep(min(0.1 * (2 ** (retries - 1)), max(0, deadline - time.monotonic())))
                    continue

                if response.status_code == 200:
                    try:
                        content = response.json()["choices"][0]["message"]["content"]
                    except (KeyError, IndexError, TypeError, ValueError):
                        return "fatal", "", 200, "Groq returned an invalid completion response."
                    if isinstance(content, str) and content.strip():
                        return "success", content.strip(), 200, ""
                    return "fatal", "", 200, "Groq returned an empty completion."

                provider_error = self._response_error(response)
                logger.warning(
                    "Groq request rejected status=%d model=%s key_name=%s",
                    response.status_code,
                    model,
                    key_name,
                )
                error_text = self._format_provider_error(response.status_code, model)
                if self._is_auth_failure(response.status_code, provider_error):
                    details = " ".join(provider_error.values())
                    return "auth", "", response.status_code, details
                if response.status_code == 429:
                    return "rate_limit", "", self._rate_limit_seconds(response.headers), error_text
                if response.status_code == 413 or self._is_oversized(provider_error):
                    if oversized_attempt == 0 and token_budget > 1:
                        token_budget = max(1, token_budget // 2)
                        break
                    return "oversized", "", response.status_code, error_text
                if response.status_code == 404 or self._is_model_unavailable(provider_error):
                    return "model_unavailable", "", response.status_code, error_text
                if response.status_code >= 500:
                    retries += 1
                    if retries > TRANSIENT_RETRIES:
                        return "transient", "", response.status_code, error_text
                    time.sleep(min(0.1 * (2 ** (retries - 1)), max(0, deadline - time.monotonic())))
                    continue
                return "fatal", "", response.status_code, error_text
            else:
                return "transient", "", 0, "Groq request deadline exceeded."
            if oversized_attempt == 1:
                return "oversized", "", 413, "Groq rejected the reduced completion budget."
        return "oversized", "", 413, "Groq rejected the reduced completion budget."

    @staticmethod
    def _response_error(response: httpx.Response) -> dict[str, str]:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        if not isinstance(error, dict):
            error = {}
        return {
            "type": str(error.get("type") or "unknown"),
            "code": str(error.get("code") or "unknown"),
            "message": str(error.get("message") or "Groq returned an empty or unrecognized error response."),
        }

    @staticmethod
    def _format_provider_error(status: int, model: str) -> str:
        return f"Groq chat completion failed (HTTP {status}, model '{model}')."

    def _rate_limit_scope(self, index: int) -> str:
        bucket_name = f"GROQ_ORG_BUCKET_{self._key_slots[index]}"
        bucket = os.getenv(bucket_name, "").strip()
        return f"bucket:{bucket}" if bucket else f"key:{self._key_names[index]}"

    @staticmethod
    def _rate_limit_seconds(headers: httpx.Headers) -> float:
        values = []
        retry_after = headers.get("retry-after")
        if retry_after:
            try:
                values.append(float(retry_after))
            except ValueError:
                try:
                    reset_at = parsedate_to_datetime(retry_after)
                    values.append((reset_at - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
        for name, value in headers.items():
            if not name.lower().startswith("x-ratelimit-reset") or not value:
                continue
            match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*", value, re.IGNORECASE)
            if match:
                amount = float(match.group(1))
                unit = (match.group(2) or "s").lower()
                values.append(amount / 1000 if unit == "ms" else amount * {"s": 1, "m": 60, "h": 3600}[unit])
        return min(max(max(values, default=60.0), 1.0), 3600.0)

    @staticmethod
    def _is_auth_failure(status: int, error: dict[str, str]) -> bool:
        return status in (401, 403) or bool(re.search(
            r"organization.{0,30}(restricted|deactivated|suspended)|account.{0,30}(suspended|deactivated)|"
            r"(invalid|unauthorized).{0,20}(api )?key|permission denied|not authorized",
            " ".join(error.values()),
            re.IGNORECASE,
        ))

    @staticmethod
    def _auth_reason_code(status: int, details: str) -> str:
        text = details.lower()
        if re.search(r"organization.{0,30}(restricted|deactivated|suspended)", text):
            return "organization_restricted"
        if re.search(r"account.{0,30}(suspended|deactivated)", text):
            return "account_suspended"
        if re.search(r"(invalid|unauthorized).{0,20}(api )?key", text):
            return "invalid_api_key"
        if "permission" in text:
            return "permission_denied"
        return f"auth_http_{status}"

    @staticmethod
    def _is_oversized(error: dict[str, str]) -> bool:
        return bool(re.search(
            r"context length|context_length|too many tokens|request too large|maximum context|prompt is too long",
            " ".join(error.values()),
            re.IGNORECASE,
        ))

    @staticmethod
    def _is_model_unavailable(error: dict[str, str]) -> bool:
        return bool(re.search(
            r"model.{0,30}(not found|unsupported|unavailable|deprecated)|model_not_found",
            " ".join(error.values()),
            re.IGNORECASE,
        ))

    def _pool_exhaustion_message(self) -> str:
        names = ", ".join(self._key_names)
        return (
            f"Groq key pool is exhausted for this request ({names}). "
            "Provide keys from an active Groq organization and retry after any quarantine or cooldown expires."
        )


groq_keys = GroqKeyPool()
