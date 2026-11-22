import os
import unittest
from unittest.mock import Mock, patch

from groq_provider import GroqKeyPool, GroqUnavailable


class GroqKeyPoolTests(unittest.TestCase):
    @patch.dict(os.environ, {"GROQ_API_KEY_10": "test-key-ten", "GROQ_API_KEY_12": "test-key-twelve"}, clear=True)
    def test_numeric_suffix_keys_load(self):
        self.assertEqual(GroqKeyPool().key_count, 2)

    @patch.dict(os.environ, {"GROQ_API_KEY_1": "test-key-one", "GROQ_API_KEY_2": "test-key-two"})
    @patch("groq_provider.httpx.post")
    def test_rate_limited_key_rotates_to_next_key(self, post):
        limited = Mock(status_code=429, headers={"retry-after": "60"})
        success = Mock(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": "Grounded reply"}}]},
        )
        post.side_effect = [limited, success]
        pool = GroqKeyPool()

        result, slot = pool.complete([{"role": "user", "content": "test"}])

        self.assertEqual(result, "Grounded reply")
        self.assertEqual(slot, 2)
        self.assertIn("Bearer test-key-one", post.call_args_list[0].kwargs["headers"]["Authorization"])
        self.assertIn("Bearer test-key-two", post.call_args_list[1].kwargs["headers"]["Authorization"])

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_keys_raise_provider_unavailable(self):
        pool = GroqKeyPool()
        with self.assertRaises(GroqUnavailable):
            pool.complete([{"role": "user", "content": "test"}])


if __name__ == "__main__":
    unittest.main()
