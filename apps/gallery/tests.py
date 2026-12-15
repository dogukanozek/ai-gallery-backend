from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase
from rest_framework import status
from rest_framework.test import APIClient


class HealthCheckTests(SimpleTestCase):
    """Tests for the /api/health/ connectivity probe."""

    def setUp(self):
        self.client = APIClient()

    @patch("apps.gallery.views._check_redis", return_value="ok")
    @patch(
        "apps.gallery.views._check_database",
        return_value={"database": "ok", "pgvector": "available:0.8.0"},
    )
    def test_health_ok(self, mock_db, mock_redis):
        response = self.client.get("/api/health/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "single_user_local")
        self.assertEqual(data["services"]["database"], "ok")
        self.assertEqual(data["services"]["redis"], "ok")

    @patch("apps.gallery.views._check_redis", return_value="error")
    @patch(
        "apps.gallery.views._check_database",
        return_value={"database": "ok", "pgvector": "available:0.8.0"},
    )
    def test_health_degraded_when_redis_down(self, mock_db, mock_redis):
        response = self.client.get("/api/health/")
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["services"]["redis"], "error")
