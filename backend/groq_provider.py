import os
import threading
import time
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=False)


class GroqUnavailable(Exception):
    pass


class GroqKeyPool:
    def __init__(self) -> None:
        self._keys = [
            os.getenv(f"GROQ_API_KEY_{index}", "").strip()
            for index in range(1, 13)
        ]
        self._keys = [key for key in self._keys if key]
        self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self._cursor = 0
        self._cooldowns: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self._keys)

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, int]:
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
        for index in eligible:
            key = self._keys[index]
            try:
                response = httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": 0.1,
                        "max_tokens": 220,
                    },
                    timeout=20.0,
                )
            except httpx.RequestError:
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
                return content.strip(), index + 1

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

            raise GroqUnavailable(f"Groq rejected the completion request (status: {response.status_code})")

        raise GroqUnavailable(f"No Groq key could complete the request (last status: {last_status})")


groq_keys = GroqKeyPool()
