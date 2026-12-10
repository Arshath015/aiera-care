import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import httpx
from sqlalchemy import Column, MetaData, String, Table, create_engine, select
from sqlalchemy.exc import SQLAlchemyError

from groq_provider import (
    GroqCancellationToken,
    GroqDatabaseStateStore,
    GroqKeyPool,
    GroqRequestCancelled,
    GroqUnavailable,
    InMemoryGroqStateStore,
)


class GroqKeyPoolTests(unittest.TestCase):
    def make_pool(self, state_store=None):
        return GroqKeyPool(state_store=state_store or InMemoryGroqStateStore())

    @patch.dict(os.environ, {"GROQ_API_KEY_10": "test-key-ten", "GROQ_API_KEY_12": "test-key-twelve"}, clear=True)
    def test_numeric_suffix_keys_load(self):
        self.assertEqual(self.make_pool().key_count, 2)

    @patch.dict(os.environ, {
        "GROQ_API_KEY_2": "test-key-two",
        "GROQ_API_KEY_13": "test-key-thirteen",
        "GROQ_API_KEY_22": "test-key-twenty-two",
        "GROQ_API_KEY_EXTRA": "not-a-numbered-key",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_keys_above_previous_limit_are_loaded_and_rotated_in_numeric_order(self, post):
        limited = Mock(
            status_code=429,
            headers={"retry-after": "60"},
            json=lambda: {"error": {
                "message": "Rate limit reached.",
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
            }},
        )
        success = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        )
        post.side_effect = [limited, limited, success]
        pool = self.make_pool()

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual(pool.key_count, 3)
        self.assertEqual((result, slot), ("ok", 22))
        self.assertEqual(
            [call.kwargs["headers"]["Authorization"] for call in post.call_args_list],
            ["Bearer test-key-two", "Bearer test-key-thirteen", "Bearer test-key-twenty-two"],
        )

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key-one", "GROQ_API_KEY_2": "test-key-two"})
    @patch("groq_provider.httpx.post")
    def test_rate_limited_key_rotates_to_next_key(self, post):
        limited = Mock(
            status_code=429,
            headers={"retry-after": "60", "x-request-id": "req-rate-limit"},
            json=lambda: {"error": {
                "message": "Rate limit reached for this key.",
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
            }},
        )
        success = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "Grounded reply"}}]},
        )
        post.side_effect = [limited, success]
        pool = self.make_pool()

        with self.assertLogs("groq_provider", level="WARNING") as captured:
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual(result, "Grounded reply")
        self.assertEqual(slot, 2)
        self.assertIn("status=429", captured.output[0])
        self.assertIn("key_name=GROQ_API_KEY_1", captured.output[0])
        self.assertIn("Bearer test-key-one", post.call_args_list[0].kwargs["headers"]["Authorization"])
        self.assertIn("Bearer test-key-two", post.call_args_list[1].kwargs["headers"]["Authorization"])

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_keys_raise_provider_unavailable(self):
        pool = self.make_pool()
        with self.assertRaises(GroqUnavailable):
            pool.complete([{"role": "user", "content": "test"}])

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key", "GROQ_MODEL": "openai/gpt-oss-120b"}, clear=True)
    @patch("groq_provider.httpx.post")
    def test_available_reasoning_model_uses_chat_endpoint_and_supported_payload(self, post):
        post.return_value = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": '{"symptoms":["rash"]}'}}]},
        )
        pool = self.make_pool()

        result, slot = pool.complete(
            [{"role": "user", "content": "synthetic note"}],
            max_tokens=1400,
            response_format={"type": "json_object"},
        )

        self.assertEqual(result, '{"symptoms":["rash"]}')
        self.assertEqual(slot, 1)
        request = post.call_args
        self.assertEqual(request.args[0], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(request.kwargs["json"]["model"], "openai/gpt-oss-120b")
        self.assertEqual(request.kwargs["json"]["max_completion_tokens"], 1400)
        self.assertEqual(request.kwargs["json"]["reasoning_effort"], "low")
        self.assertNotIn("max_tokens", request.kwargs["json"])

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key"}, clear=True)
    @patch("groq_provider.httpx.stream")
    def test_streaming_completion_emits_sse_deltas_and_returns_full_text(self, stream):
        response = Mock(
            status_code=200,
            iter_lines=lambda: iter([
                'data: {"choices":[{"delta":{"content":"Hello "}}]}',
                'data: {"choices":[{"delta":{"content":"there."}}]}',
                "data: [DONE]",
            ]),
        )
        stream.return_value.__enter__.return_value = response
        pool = self.make_pool()
        deltas = []

        result, slot = pool.complete(
            [{"role": "user", "content": "synthetic note"}],
            stream_callback=deltas.append,
        )

        self.assertEqual((result, slot), ("Hello there.", 1))
        self.assertEqual(deltas, ["Hello ", "there."])
        self.assertTrue(stream.call_args.kwargs["json"]["stream"])

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key"}, clear=True)
    @patch("groq_provider.httpx.stream")
    def test_cancellation_closes_active_stream_and_stops_emitting_deltas(self, stream):
        response = Mock(
            status_code=200,
            iter_lines=lambda: iter([
                'data: {"choices":[{"delta":{"content":"first"}}]}',
                'data: {"choices":[{"delta":{"content":"stale"}}]}',
            ]),
        )
        stream.return_value.__enter__.return_value = response
        pool = self.make_pool()
        cancellation_token = GroqCancellationToken()
        deltas = []

        def cancel_after_first_delta(value):
            deltas.append(value)
            cancellation_token.cancel()

        with self.assertRaises(GroqRequestCancelled):
            pool.complete(
                [{"role": "user", "content": "synthetic note"}],
                stream_callback=cancel_after_first_delta,
                cancellation_token=cancellation_token,
            )

        self.assertEqual(deltas, ["first"])
        response.close.assert_called_once_with()

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key-one", "GROQ_API_KEY_2": "test-key-two"}, clear=True)
    @patch("groq_provider.httpx.stream")
    def test_partial_stream_is_reset_before_rotating_to_another_key(self, stream):
        def interrupted_lines():
            yield 'data: {"choices":[{"delta":{"content":"partial"}}]}'
            raise httpx.ReadError("connection interrupted")

        first_response = MagicMock(status_code=200)
        first_response.iter_lines.return_value = interrupted_lines()
        second_response = MagicMock(status_code=200)
        second_response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"content":"complete"}}]}',
            "data: [DONE]",
        ])
        first_context = MagicMock()
        first_context.__enter__.return_value = first_response
        second_context = MagicMock()
        second_context.__enter__.return_value = second_response
        stream.side_effect = [first_context, second_context]
        pool = self.make_pool()
        deltas = []

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete(
                [{"role": "user", "content": "synthetic note"}],
                stream_callback=deltas.append,
            )

        self.assertEqual((result, slot), ("complete", 1))
        self.assertEqual(deltas, ["partial", "", "complete"])

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key-one", "GROQ_API_KEY_2": "test-key-two"})
    @patch("groq_provider.httpx.post")
    def test_model_not_found_falls_back_to_another_model_without_quarantining_key(self, post):
        missing_model = Mock(
            status_code=404,
            headers={"x-request-id": "req-test"},
            json=lambda: {"error": {
                "message": "The model `test-key-one` failed for note: synthetic confidential patient symptom.",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }},
        )
        success = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        )
        post.side_effect = [missing_model, success]
        pool = self.make_pool()
        messages = [{"role": "user", "content": "synthetic confidential patient symptom."}]

        with self.assertLogs("groq_provider", level="WARNING") as captured:
            result, slot = pool.complete(messages)

        self.assertEqual((result, slot), ("ok", 1))
        self.assertEqual(
            [call.kwargs["json"]["model"] for call in post.call_args_list],
            ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"],
        )
        self.assertIn("status=404", captured.output[0])
        self.assertIn("key_name=GROQ_API_KEY_1", captured.output[0])
        self.assertNotIn("test-key-one", captured.output[0])
        self.assertNotIn("synthetic confidential patient symptom", captured.output[0])

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_API_KEY_2": "synthetic-secret-two",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "model/backup",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_auth_failure_quarantines_exact_slot_and_fails_over(self, post):
        forbidden = Mock(
            status_code=403,
            headers={},
            json=lambda: {"error": {
                "message": "Organization is restricted.",
                "type": "organization_restricted",
                "code": "organization_restricted",
            }},
        )
        success = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        )
        post.side_effect = [forbidden, success]
        store = InMemoryGroqStateStore()
        pool = self.make_pool(store)

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("ok", 2))
        quarantine = store.quarantines()
        self.assertEqual(set(quarantine), {"GROQ_API_KEY_1"})
        until, reason = quarantine["GROQ_API_KEY_1"]
        remaining = until - datetime.now(timezone.utc)
        self.assertGreaterEqual(remaining.total_seconds(), 23 * 60 * 60)
        self.assertLessEqual(remaining.total_seconds(), 24 * 60 * 60)
        self.assertEqual(reason, "organization_restricted")

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_API_KEY_3": "synthetic-secret-three",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_quarantined_slot_is_skipped_without_shifting_original_key_slots(self, post):
        store = InMemoryGroqStateStore()
        store.quarantine(
            "GROQ_API_KEY_1",
            datetime.now(timezone.utc) + timedelta(hours=24),
            "invalid_api_key",
        )
        post.return_value = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "slot three"}}]},
        )
        pool = self.make_pool(store)

        result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("slot three", 3))
        self.assertEqual(len(post.call_args_list), 1)

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_API_KEY_2": "synthetic-secret-two",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "model/backup",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_auth_and_model_errors_fall_through_to_another_model(self, post):
        rejected = Mock(
            status_code=401,
            headers={},
            json=lambda: {"error": {"message": "Invalid API key.", "type": "authentication_error", "code": "invalid_api_key"}},
        )
        missing_model = Mock(
            status_code=404,
            headers={},
            json=lambda: {"error": {"message": "Model not found.", "type": "invalid_request_error", "code": "model_not_found"}},
        )
        success = Mock(status_code=200, headers={}, json=lambda: {"choices": [{"message": {"content": "backup"}}]})
        post.side_effect = [rejected, missing_model, success]
        store = InMemoryGroqStateStore()
        pool = self.make_pool(store)

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("backup", 2))
        self.assertEqual(store.quarantines()["GROQ_API_KEY_1"][1], "invalid_api_key")
        self.assertEqual(
            [call.kwargs["json"]["model"] for call in post.call_args_list],
            ["model/primary", "model/primary", "model/backup"],
        )

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "model/backup",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_rate_limit_uses_headers_and_does_not_quarantine_key(self, post):
        limited = Mock(
            status_code=429,
            headers={"x-ratelimit-reset-requests": "2m"},
            json=lambda: {"error": {"message": "Rate limit reached.", "type": "rate_limit_error", "code": "rate_limit_exceeded"}},
        )
        success = Mock(status_code=200, headers={}, json=lambda: {"choices": [{"message": {"content": "ok"}}]})
        post.side_effect = [limited, success]
        store = InMemoryGroqStateStore()
        pool = self.make_pool(store)

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("ok", 1))
        self.assertEqual(
            [call.kwargs["json"]["model"] for call in post.call_args_list],
            ["model/primary", "model/backup"],
        )
        self.assertEqual(store.quarantines(), {})
        self.assertGreater(
            (store.cooldown("key:GROQ_API_KEY_1", "model/primary") - datetime.now(timezone.utc)).total_seconds(),
            100,
        )

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_expired_quarantine_allows_original_slot_again(self, post):
        store = InMemoryGroqStateStore()
        store.quarantine(
            "GROQ_API_KEY_1",
            datetime.now(timezone.utc) - timedelta(seconds=1),
            "invalid_api_key",
        )
        post.return_value = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "recovered"}}]},
        )

        result, slot = self.make_pool(store).complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("recovered", 1))
        post.assert_called_once()

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_oversized_request_reduces_completion_budget_without_quarantine(self, post):
        too_large = Mock(
            status_code=413,
            headers={},
            json=lambda: {"error": {"message": "Request too large.", "type": "invalid_request_error", "code": "request_too_large"}},
        )
        success = Mock(status_code=200, headers={}, json=lambda: {"choices": [{"message": {"content": "ok"}}]})
        post.side_effect = [too_large, success]
        store = InMemoryGroqStateStore()

        result, slot = self.make_pool(store).complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("ok", 1))
        self.assertEqual([call.kwargs["json"]["max_completion_tokens"] for call in post.call_args_list], [220, 110])
        self.assertEqual(store.quarantines(), {})

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-one",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_server_error_retries_with_bounded_backoff(self, post):
        unavailable = Mock(
            status_code=503,
            headers={},
            json=lambda: {"error": {"message": "Temporary outage.", "type": "server_error", "code": "unavailable"}},
        )
        success = Mock(status_code=200, headers={}, json=lambda: {"choices": [{"message": {"content": "ok"}}]})
        post.side_effect = [unavailable, success]
        store = InMemoryGroqStateStore()

        with patch("groq_provider.time.sleep"):
            result, slot = self.make_pool(store).complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual((result, slot), ("ok", 1))
        self.assertEqual(post.call_count, 2)
        self.assertEqual(store.quarantines(), {})

    @patch.dict(os.environ, {
        "GROQ_API_KEY_1": "synthetic-secret-do-not-leak",
        "GROQ_MODEL": "model/primary",
        "GROQ_FALLBACK_MODELS": "",
    }, clear=True)
    @patch("groq_provider.httpx.post")
    def test_exhaustion_error_and_persisted_state_only_include_slot_name(self, post):
        denied = Mock(
            status_code=401,
            headers={},
            json=lambda: {"error": {
                "message": "Invalid API key synthetic-secret-do-not-leak.",
                "type": "authentication_error",
                "code": "invalid_api_key",
            }},
        )
        post.return_value = denied
        with tempfile.TemporaryDirectory() as directory:
            database_url = f"sqlite:///{(Path(directory) / 'groq-state.db').as_posix()}"
            store = GroqDatabaseStateStore(database_url)
            pool = self.make_pool(store)
            with self.assertLogs("groq_provider", level="WARNING") as captured:
                with self.assertRaises(GroqUnavailable) as raised:
                    pool.complete([{"role": "user", "content": "synthetic note"}])
            self.assertIn("GROQ_API_KEY_1", str(raised.exception))
            self.assertIn("active Groq organization", str(raised.exception))
            self.assertNotIn("synthetic-secret-do-not-leak", str(raised.exception))
            self.assertNotIn("synthetic-secret-do-not-leak", "\n".join(captured.output))
            reloaded = GroqDatabaseStateStore(database_url)
            self.assertTrue(reloaded.refresh())
            self.assertEqual(set(reloaded.quarantines()), {"GROQ_API_KEY_1"})
            self.assertNotIn("synthetic-secret-do-not-leak", repr(reloaded.quarantines()))
            reloaded.close()
            store.close()

    def test_existing_usage_snapshot_without_quarantine_fields_remains_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            database_url = f"sqlite:///{(Path(directory) / 'legacy.db').as_posix()}"
            engine = create_engine(database_url)
            legacy_metadata = MetaData()
            usage_snapshot = Table(
                "usage_snapshot",
                legacy_metadata,
                Column("snapshot_id", String, primary_key=True),
                Column("usage_json", String, nullable=False),
            )
            legacy_metadata.create_all(engine)
            with engine.begin() as connection:
                connection.execute(usage_snapshot.insert().values(snapshot_id="existing", usage_json='{"requests":4}'))

            store = GroqDatabaseStateStore(database_url)
            self.assertTrue(store.refresh())
            with engine.connect() as connection:
                row = connection.execute(select(usage_snapshot)).mappings().one()

            self.assertEqual(row["usage_json"], '{"requests":4}')
            self.assertEqual(store.quarantines(), {})
            store.close()
            engine.dispose()

    def test_database_outage_uses_last_loaded_memory_state(self):
        with tempfile.TemporaryDirectory() as directory:
            database_url = f"sqlite:///{(Path(directory) / 'cached-state.db').as_posix()}"
            store = GroqDatabaseStateStore(database_url)
            self.assertTrue(store.refresh())
            expiry = datetime.now(timezone.utc) + timedelta(hours=24)
            store.quarantine("GROQ_API_KEY_12", expiry, "account_suspended")

            with patch.object(store._engine, "connect", side_effect=SQLAlchemyError("unavailable")):
                self.assertTrue(store.refresh())

            self.assertEqual(store.quarantines()["GROQ_API_KEY_12"], (expiry, "account_suspended"))
            store.close()


if __name__ == "__main__":
    unittest.main()
