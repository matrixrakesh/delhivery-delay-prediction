"""Tests for the HTTP API router and live ThreadingHTTPServer endpoints."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delhivery_delay.api.router import APIRouter  # noqa: E402
from delhivery_delay.api.server import DelayAPIServer  # noqa: E402
from delhivery_delay.config.settings import APIConfig, AppSettings, PathConfig  # noqa: E402
from delhivery_delay.pipeline.orchestrator import DelayPredictionPipeline  # noqa: E402


class TestAPIRouterAndServer(unittest.TestCase):
    """Exercise APIRouter dispatch and live HTTP requests against trained artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls.settings = AppSettings(
            environment="test",
            log_level="WARNING",
            log_format="text",
            paths=PathConfig(
                base_dir=base,
                data_dir=base / "data",
                models_dir=base / "models",
                outputs_dir=base / "outputs",
            ),
            api=APIConfig(host="127.0.0.1", port=0),
        )
        DelayPredictionPipeline(cls.settings).run_all()
        cls.router = APIRouter(cls.settings)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_health_and_segments_routes(self) -> None:
        health = self.router.dispatch("GET", "/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.body["model_ready"])

        segments = self.router.dispatch("GET", "/segments")
        self.assertEqual(segments.status_code, 200)
        self.assertEqual(segments.body["count"], 24)

    def test_predict_and_batch_routes(self) -> None:
        sample = {
            "shipment_id": "API100",
            "hub_id": "HUB24",
            "service_type": "Express",
            "dispatch_time": "2026-09-20 19:30",
            "n_stops": 90,
            "distance_km": 650.0,
            "rain_flag": 1,
            "sale_event_flag": 1,
            "payment_mode": "COD",
        }
        single = self.router.dispatch("POST", "/predict", sample)
        self.assertEqual(single.status_code, 200)
        self.assertEqual(single.body["shipment_id"], "API100")
        self.assertIn("delay_probability", single.body)
        self.assertIn("action", single.body)

        batch = self.router.dispatch("POST", "/predict/batch", {"shipments": [sample]})
        self.assertEqual(batch.status_code, 200)
        self.assertEqual(batch.body["count"], 1)

    def test_validation_and_not_found_errors(self) -> None:
        missing = self.router.dispatch("POST", "/predict", {"hub_id": "HUB01"})
        self.assertEqual(missing.status_code, 400)

        bad_optional = self.router.dispatch(
            "POST",
            "/predict",
            {
                "hub_id": "HUB01",
                "service_type": "Express",
                "dispatch_time": "2026-07-10 10:00",
                "n_stops": 30,
                "label_print_batch": "not-an-int",
            },
        )
        self.assertEqual(bad_optional.status_code, 400)

        bad_date = self.router.dispatch(
            "POST",
            "/predict",
            {
                "hub_id": "HUB01",
                "service_type": "Express",
                "dispatch_time": "not-a-timestamp",
                "n_stops": 30,
            },
        )
        self.assertEqual(bad_date.status_code, 422)

        unknown_route = self.router.dispatch("GET", "/does-not-exist")
        self.assertEqual(unknown_route.status_code, 404)

    def test_live_http_server_roundtrip(self) -> None:
        server = DelayAPIServer(self.settings, self.router)
        host, port = server.start()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = urllib.request.Request(
                f"http://{host}:{port}/predict",
                data=json.dumps(
                    {
                        "hub_id": "HUB01",
                        "service_type": "Economy",
                        "dispatch_time": "2026-07-10 10:00",
                        "n_stops": 45,
                        "distance_km": 120.0,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                pred = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pred["hub_id"], "HUB01")
        finally:
            server.stop()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
