import os
import unittest
from unittest.mock import MagicMock, Mock, patch

import httpx
from groq_provider import GroqCancellationToken, GroqKeyPool, GroqRequestCancelled, GroqUnavailable


class GroqKeyPoolTests(unittest.TestCase):
    @patch.dict(os.environ, {"GROQ_API_KEY_10": "test-key-ten", "GROQ_API_KEY_12": "test-key-twelve"}, clear=True)
    def test_numeric_suffix_keys_load(self):
        self.assertEqual(GroqKeyPool().key_count, 2)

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
        pool = GroqKeyPool()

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
        pool = GroqKeyPool()

        with self.assertLogs("groq_provider", level="WARNING") as captured:
            result, slot = pool.complete([{"role": "user", "content": "synthetic note"}])

        self.assertEqual(result, "Grounded reply")
        self.assertEqual(slot, 2)
        self.assertIn("error_type=rate_limit_error", captured.output[0])
        self.assertIn("error_code=rate_limit_exceeded", captured.output[0])
        self.assertIn("Rate limit reached for this key.", captured.output[0])
        self.assertIn("request_id=req-rate-limit", captured.output[0])
        self.assertIn("Bearer test-key-one", post.call_args_list[0].kwargs["headers"]["Authorization"])
        self.assertIn("Bearer test-key-two", post.call_args_list[1].kwargs["headers"]["Authorization"])

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_keys_raise_provider_unavailable(self):
        pool = GroqKeyPool()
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
        pool = GroqKeyPool()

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
        pool = GroqKeyPool()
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
        pool = GroqKeyPool()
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
        pool = GroqKeyPool()
        deltas = []

        with self.assertLogs("groq_provider", level="WARNING"):
            result, slot = pool.complete(
                [{"role": "user", "content": "synthetic note"}],
                stream_callback=deltas.append,
            )

        self.assertEqual((result, slot), ("complete", 2))
        self.assertEqual(deltas, ["partial", "", "complete"])

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key-one", "GROQ_API_KEY_2": "test-key-two"})
    @patch("groq_provider.httpx.post")
    def test_model_not_found_rotates_key_and_logs_safe_provider_details(self, post):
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
        pool = GroqKeyPool()
        messages = [{"role": "user", "content": "synthetic confidential patient symptom."}]

        with self.assertLogs("groq_provider", level="WARNING") as captured:
            result, slot = pool.complete(messages)

        self.assertEqual((result, slot), ("ok", 2))
        self.assertIn("status=404", captured.output[0])
        self.assertIn("error_type=invalid_request_error", captured.output[0])
        self.assertIn("error_code=model_not_found", captured.output[0])
        self.assertIn("[REDACTED]", captured.output[0])
        self.assertIn("[REQUEST CONTENT REDACTED]", captured.output[0])
        self.assertNotIn("test-key-one", captured.output[0])
        self.assertNotIn("synthetic confidential patient symptom", captured.output[0])


if __name__ == "__main__":
    unittest.main()
