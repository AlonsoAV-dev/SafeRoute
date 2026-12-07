import unittest
from dataclasses import replace
from unittest.mock import Mock
from urllib.error import HTTPError

from app.services.google_traffic import GoogleTrafficService, TrafficSnapshot, TrafficSpan, decode_polyline
from app.services.routing_config import RoutingSettings


def response(state="SLOW"):
    return {"routes": [{"polyline": {"geoJsonLinestring": {"coordinates": [
        [-77.0, -12.0], [-76.999, -12.0], [-76.998, -12.0]]}},
        "travelAdvisory": {"speedReadingIntervals": [
            {"endPolylinePointIndex": 2, "speed": state}]}}]}


class GoogleTrafficTests(unittest.TestCase):
    def test_map_layer_preserves_speed_boundaries_and_unobserved_gaps(self):
        a, b, c, d, e, f = [(-12., -77. + i * .001) for i in range(6)]
        snapshot = TrafficSnapshot((TrafficSpan(a, b, "SLOW", .5), TrafficSpan(b, c, "SLOW", .5),
                                    TrafficSpan(c, d, "TRAFFIC_JAM", 1), TrafficSpan(e, f, "TRAFFIC_JAM", 1)),
                                   "ok", fetched_at="2026-10-15T18:00:00Z")
        layer = snapshot.map_layer("drive")
        self.assertTrue(layer["enabled"])
        self.assertEqual([s["state"] for s in layer["segments"]], ["SLOW", "TRAFFIC_JAM", "TRAFFIC_JAM"])
        self.assertEqual([len(s["coordinates"]) for s in layer["segments"]], [3, 2, 2])
        self.assertEqual(layer["segments"][1]["coordinates"][-1], {"lat": d[0], "lng": d[1]})
        self.assertEqual(layer["segments"][2]["coordinates"][0], {"lat": e[0], "lng": e[1]})
        self.assertEqual(layer["fetched_at"], snapshot.fetched_at)

    def test_map_layer_is_empty_for_walk_and_provider_failures(self):
        snapshot = TrafficSnapshot((TrafficSpan((-12., -77.), (-12., -76.99), "SLOW", .5),), "ok")
        self.assertEqual(snapshot.map_layer("walk")["segments"], [])
        self.assertFalse(snapshot.map_layer("walk")["enabled"])
        layer = TrafficSnapshot(status="timeout").map_layer("drive")
        self.assertEqual(layer["status"], "timeout")
        self.assertEqual(layer["segments"], [])
        self.assertIsNone(layer["provider"])

    def settings(self, **overrides):
        return replace(RoutingSettings(), google_traffic_enabled=True,
                       google_maps_api_key="test-only-key", **overrides)

    def test_normalization_is_configurable(self):
        settings = self.settings(traffic_slow_score=.7)
        self.assertEqual([settings.traffic_score(x) for x in ("NORMAL", "SLOW", "TRAFFIC_JAM")], [0, .7, 1])
        self.assertEqual(settings.traffic_score("UNRECOGNIZED"), 0)

    def test_default_start_and_exclusive_interval_cover_both_segments(self):
        transport = Mock(return_value=response())
        service = GoogleTrafficService(self.settings(), transport=transport)
        snapshot = service.get_traffic((-12., -77.), (-12., -76.998))
        self.assertTrue(snapshot.enabled)
        self.assertEqual(len(snapshot.spans), 2)
        body = transport.call_args.args[0]
        self.assertEqual(body["travelMode"], "DRIVE")
        self.assertEqual(body["routingPreference"], "TRAFFIC_AWARE")
        self.assertFalse(body["computeAlternativeRoutes"])
        self.assertEqual(body["extraComputations"], ["TRAFFIC_ON_POLYLINE"])

    def test_timeout_http_quota_empty_and_missing_intervals_fall_back(self):
        cases = [(TimeoutError(), "timeout"),
                 (HTTPError("https://example.test", 429, "quota", {}, None), "quota_exceeded"),
                 (HTTPError("https://example.test", 403, "denied", {}, None), "http_403"),
                 ({"routes": []}, "no_routes"),
                 ({"routes": [{"polyline": response()["routes"][0]["polyline"]}]}, "no_intervals")]
        for value, status in cases:
            with self.subTest(status=status):
                transport = Mock(side_effect=value) if isinstance(value, Exception) else Mock(return_value=value)
                service = GoogleTrafficService(self.settings(), transport=transport)
                with self.assertLogs("uvicorn.error", level="WARNING") as logged:
                    snapshot = service.get_traffic((-12., -77.), (-12., -76.998))
                self.assertFalse(snapshot.enabled)
                self.assertEqual(snapshot.status, status)
                self.assertNotIn("test-only-key", " ".join(logged.output))

    def test_disabled_or_missing_key_makes_no_http_request(self):
        for settings, status in ((RoutingSettings(), "disabled"),
                                  (replace(RoutingSettings(), google_traffic_enabled=True), "missing_key")):
            transport = Mock()
            result = GoogleTrafficService(settings, transport).get_traffic((-12., -77.), (-12., -76.998))
            self.assertEqual(result.status, status)
            transport.assert_not_called()

    def test_ttl_cache_is_reused_then_expires(self):
        transport = Mock(return_value=response())
        service = GoogleTrafficService(self.settings(google_traffic_cache_ttl_seconds=3), transport, clock=lambda: 3600)
        now = [0.0]
        service.cache.clock = lambda: now[0]
        self.assertFalse(service.get_traffic((-12., -77.), (-12., -76.998)).cache_hit)
        self.assertTrue(service.get_traffic((-12., -77.), (-12., -76.998)).cache_hit)
        now[0] = 4
        self.assertFalse(service.get_traffic((-12., -77.), (-12., -76.998)).cache_hit)
        self.assertEqual(transport.call_count, 2)

    def test_failed_observations_are_not_cached(self):
        transport = Mock(side_effect=[TimeoutError(), response()])
        service = GoogleTrafficService(self.settings(google_traffic_cache_ttl_seconds=180), transport)
        self.assertFalse(service.get_traffic((-12., -77.), (-12., -76.998)).enabled)
        self.assertTrue(service.get_traffic((-12., -77.), (-12., -76.998)).enabled)
        self.assertEqual(transport.call_count, 2)

    def test_decodes_documented_polyline_and_rejects_truncation(self):
        self.assertEqual(decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@"),
                         [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)])
        with self.assertRaises(ValueError):
            decode_polyline("_")

    def test_rejects_interval_outside_the_polyline(self):
        invalid = response()
        invalid["routes"][0]["travelAdvisory"]["speedReadingIntervals"][0]["endPolylinePointIndex"] = 99
        result = GoogleTrafficService(self.settings(), Mock(return_value=invalid)).get_traffic((-12., -77.), (-12., -76.998))
        self.assertEqual(result.status, "invalid_response")


if __name__ == "__main__":
    unittest.main()
