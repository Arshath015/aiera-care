import json
import os
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import httpx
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


class GroqKeyPool:
    def __init__(self) -> None:
        configured_keys = []
        for name, value in os.environ.items():
            match = re.fullmatch(r"GROQ_API_KEY_(\d+)", name)
            if match and value.strip():
                configured_keys.append((int(match.group(1)), value.strip()))
        configured_keys.sort(key=lambda item: item[0])
        self._key_slots = [slot for slot, _ in configured_keys]
        self._keys = [key for _, key in configured_keys]
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self._cursor = 0
        self._cooldowns: dict[str, float] = {}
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

        with self._lock:
            start = self._cursor
            now = time.monotonic()
            eligible = [
                (start + offset) % len(self._keys)
                for offset in range(len(self._keys))
                if self._cooldowns.get(self._keys[(start + offset) % len(self._keys)], 0) <= now
            ]

        if not eligible:
            raise GroqUnavailable("All configured Groq keys are temporarily rate-limited")

        last_status: Optional[int] = None
        last_error = ""
        for index in eligible:
            if cancellation_token and cancellation_token.cancelled:
                raise GroqRequestCancelled()
            key = self._keys[index]
            key_slot = self._key_slots[index]
            streamed_any = False
            try:
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_completion_tokens": max_tokens,
                    **({"reasoning_effort": "low"} if self.model.startswith("openai/gpt-oss-") else {}),
                    **({"response_format": response_format} if response_format else {}),
                    **({"stream": True} if stream_callback else {}),
                }
                headers = {"Authorization": f"Bearer {key}"}
                if stream_callback:
                    with httpx.stream(
                        "POST",
                        GROQ_CHAT_COMPLETIONS_URL,
                        headers=headers,
                        json=payload,
                        timeout=20.0,
                    ) as response:
                        if cancellation_token:
                            cancellation_token.attach_stream(response.close)
                        try:
                            if cancellation_token and cancellation_token.cancelled:
                                raise GroqRequestCancelled()
                            if response.status_code == 200:
                                content_parts = []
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
                                        content_parts.append(delta)
                                        stream_callback(delta)
                                        streamed_any = True
                                if cancellation_token and cancellation_token.cancelled:
                                    raise GroqRequestCancelled()
                                content = "".join(content_parts).strip()
                                if content:
                                    with self._lock:
                                        self._cursor = (index + 1) % len(self._keys)
                                    return content, key_slot
                                if streamed_any:
                                    stream_callback("")
                                continue
                            response.read()
                        finally:
                            if cancellation_token:
                                cancellation_token.detach_stream()
                else:
                    response = httpx.post(
                        GROQ_CHAT_COMPLETIONS_URL,
                        headers=headers,
                        json=payload,
                        timeout=20.0,
                    )
            except GroqRequestCancelled:
                raise
            except (httpx.RequestError, httpx.StreamError) as reason:
                if cancellation_token and cancellation_token.cancelled:
                    raise GroqRequestCancelled() from reason
                if streamed_any and stream_callback:
                    stream_callback("")
                safe_message = self._redact_secrets(str(reason))
                logger.warning(
                    "Groq chat completion request failed model=%s endpoint=%s error_type=%s error_message=%s key_slot=%d",
                    self.model,
                    GROQ_CHAT_COMPLETIONS_URL,
                    type(reason).__name__,
                    safe_message[:500],
                    key_slot,
                )
                last_error = f"network error: {safe_message[:300]}"
                continue

            last_status = response.status_code
            if response.status_code == 200:
                try:
                    content = response.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if not isinstance(content, str) or not content.strip():
                    continue
                with self._lock:
                    self._cursor = (index + 1) % len(self._keys)
                return content.strip(), key_slot

            provider_error = self._response_error(response)
            error_type = provider_error["type"]
            error_code = provider_error["code"]
            error_message = self._redact_request_content(
                self._redact_secrets(provider_error["message"]),
                messages,
            )[:500]
            request_id = self._redact_secrets(response.headers.get("x-request-id", "unavailable"))
            logger.warning(
                "Groq chat completion rejected status=%d model=%s endpoint=%s error_type=%s error_code=%s error_message=%s request_id=%s key_slot=%d",
                response.status_code,
                self.model,
                GROQ_CHAT_COMPLETIONS_URL,
                error_type,
                error_code,
                error_message,
                request_id,
                key_slot,
            )
            last_error = self._format_provider_error(
                response.status_code,
                error_type,
                error_code,
                error_message,
            )

            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                try:
                    cooldown = min(max(float(retry_after or 60), 10), 3600)
                except ValueError:
                    cooldown = 60
                with self._lock:
                    self._cooldowns[key] = time.monotonic() + cooldown
                    self._cursor = (index + 1) % len(self._keys)
                continue

            if response.status_code in (401, 403):
                with self._lock:
                    self._cooldowns[key] = time.monotonic() + 3600
                    self._cursor = (index + 1) % len(self._keys)
                continue

            if response.status_code >= 500:
                continue

            if response.status_code == 404 and error_code == "model_not_found":
                continue
            raise GroqUnavailable(last_error)

        if last_error:
            raise GroqUnavailable(last_error)
        raise GroqUnavailable(f"No Groq key could complete the request (last status: {last_status})")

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

    def _redact_secrets(self, message: str) -> str:
        for secret in self._keys:
            message = message.replace(secret, "[REDACTED]")
        return message

    @staticmethod
    def _redact_request_content(message: str, request_messages: list[dict[str, str]]) -> str:
        for request_message in request_messages:
            content = request_message.get("content", "")
            if content:
                message = message.replace(content, "[REQUEST CONTENT REDACTED]")
        return message

    def _format_provider_error(self, status: int, error_type: str, error_code: str, message: str) -> str:
        return (
            f"Groq chat completion failed (HTTP {status}, model '{self.model}', "
            f"type={error_type}, code={error_code}): {message}"
        )


groq_keys = GroqKeyPool()
