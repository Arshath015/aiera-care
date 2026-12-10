import os
import tempfile
import unittest

from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_test_database.name, "cors.db").replace("\\", "/"))

from main import app  # noqa: E402


class ProductionCorsTests(unittest.TestCase):
    def test_production_frontend_can_make_browser_requests(self):
        origin = "https://aiera-care.vercel.app"
        with TestClient(app) as client:
            response = client.options(
                "/api/health",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), origin)
