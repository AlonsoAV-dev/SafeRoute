import unittest
from unittest.mock import Mock, patch

import networkx as nx
from shapely import LineString

from app.services.google_traffic import TrafficSnapshot, TrafficSpan
from app.services.routing import generate_route_comparison, _compute_path, _set_safe_cost
from app.services.routing_config import RoutingSettings, normalized_edge_cost
from app.services.traffic_matching import assign_traffic_scores
from tests.test_routing import FakeRiskModel


def graph_fixture():
    graph = nx.MultiDiGraph()
    positions = {"A": (-12., -77.), "B": (-12., -76.999),
                 "C": (-11.999, -76.999), "D": (-12., -76.998)}
    for u, v, length in (("A", "B", 200), ("B", "D", 200), ("A", "C", 210), ("C", "D", 210)):
        graph.add_edge(u, v, length=length)
    return graph, "A", "D", positions.__getitem__


class TravelCostTests(unittest.TestCase):
    def test_default_vehicle_cost_ignores_risk_but_walk_preserves_it(self):
        settings = RoutingSettings()
        self.assertEqual(settings.beta_for_mode("drive"), 0)
        self.assertEqual(settings.beta_for_mode("walk"), 10)
        self.assertEqual(normalized_edge_cost(100, 0, .5, "drive", settings),
                         normalized_edge_cost(100, 1, .5, "drive", settings))
        self.assertGreater(normalized_edge_cost(100, 1, 0, "walk", settings),
                           normalized_edge_cost(100, 0, 0, "walk", settings))

    def test_walk_ignores_traffic_and_interaction(self):
        settings = RoutingSettings(alpha_distance=1, beta_risk=2, gamma_traffic=9, delta_risk_traffic=8)
        self.assertAlmostEqual(normalized_edge_cost(100, .5, 1, "walk", settings), .2)

    def test_drive_combines_normalized_scores_and_interaction(self):
        settings = RoutingSettings(alpha_distance=1, beta_risk=2, drive_beta_risk=2, gamma_traffic=3, delta_risk_traffic=4)
        self.assertAlmostEqual(normalized_edge_cost(100, .5, .5, "drive", settings), .45)

    def test_subdividing_a_street_does_not_change_cost(self):
        settings = RoutingSettings(delta_risk_traffic=3)
        whole = normalized_edge_cost(1000, .8, .5, "drive", settings)
        self.assertAlmostEqual(whole, 10 * normalized_edge_cost(100, .8, .5, "drive", settings))

    def test_negative_or_nonfinite_configuration_is_rejected(self):
        for values in ({"alpha_distance": -1}, {"delta_risk_traffic": float("nan")},
                       {"traffic_slow_score": 2}, {"walk_speed_kmh": 0}, {"drive_beta_risk": -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                RoutingSettings(**values)

    def test_normalized_astar_agrees_with_dijkstra(self):
        graph, start, end, positions = graph_fixture()
        settings = RoutingSettings(alpha_distance=.2)
        graph.graph.update(travel_costs=True, travel_mode="drive", routing_settings=settings,
                           distance_normalization_m=1000)
        for u, _, _, data in graph.edges(keys=True, data=True):
            data.update(distance_m=data["length"], risk_segment_normalized=.9 if u == "B" else .1)
        _set_safe_cost(graph, 5)
        actual = _compute_path(graph, start, end, positions, "cost_safe")
        self.assertEqual(actual, nx.dijkstra_path(graph, start, end, weight="cost_safe"))


class TrafficMatchingTests(unittest.TestCase):
    def test_mapping_failure_returns_unknown_traffic_instead_of_failing_the_route(self):
        graph, _, _, positions = graph_fixture()
        snapshot = TrafficSnapshot((TrafficSpan((-12., -77.), (-12., -76.998), "SLOW", .5),), "ok")
        with patch("app.services.traffic_matching._match", side_effect=ValueError("bad geometry")):
            result = assign_traffic_scores(graph, positions, snapshot, "drive", RoutingSettings())
        self.assertFalse(result["enabled"])
        self.assertEqual(result["status"], "matching_failed")
        self.assertTrue(all(d["traffic_score"] == 0 for _, _, d in graph.edges(data=True)))

    def test_matches_nearby_same_direction_and_rejects_reverse_and_distant_roads(self):
        graph = nx.MultiDiGraph()
        positions = {1: (-12., -77.), 2: (-12., -76.998), 3: (-11.99, -77.), 4: (-11.99, -76.998)}
        for u, v in ((1, 2), (2, 1), (3, 4)):
            graph.add_edge(u, v)
        snapshot = TrafficSnapshot((TrafficSpan(positions[1], positions[2], "TRAFFIC_JAM", 1),), "ok")
        meta = assign_traffic_scores(graph, positions.__getitem__, snapshot, "drive", RoutingSettings())
        self.assertTrue(graph[1][2][0]["traffic_known"])
        self.assertEqual(graph[1][2][0]["traffic_score"], 1)
        self.assertFalse(graph[2][1][0]["traffic_known"])
        self.assertFalse(graph[3][4][0]["traffic_known"])
        self.assertEqual(meta["matched_graph_segments"], 1)

    def test_partial_coverage_below_threshold_stays_unknown(self):
        graph = nx.MultiDiGraph()
        graph.add_edge(1, 2)
        positions = {1: (-12., -77.), 2: (-12., -76.99)}
        snapshot = TrafficSnapshot((TrafficSpan(positions[1], (-12., -76.9998), "SLOW", .5),), "ok")
        assign_traffic_scores(graph, positions.__getitem__, snapshot, "drive", RoutingSettings())
        self.assertFalse(graph[1][2][0]["traffic_known"])
        self.assertEqual(graph[1][2][0]["traffic_score"], 0)

    def test_reversed_saved_geometry_is_oriented_to_the_osm_direction(self):
        graph = nx.MultiDiGraph()
        positions = {1: (-12., -77.), 2: (-12., -76.998)}
        graph.add_edge(1, 2, geometry=LineString([(-76.998, -12.), (-77., -12.)]))
        snapshot = TrafficSnapshot((TrafficSpan(positions[1], positions[2], "NORMAL", 0),), "ok")
        assign_traffic_scores(graph, positions.__getitem__, snapshot, "drive", RoutingSettings())
        self.assertTrue(graph[1][2][0]["traffic_known"])
        self.assertEqual(graph[1][2][0]["traffic_score"], 0)


class ModeRoutingTests(unittest.TestCase):
    def test_vehicle_zero_risk_keeps_red_roads_and_is_invariant_to_risk_scores(self):
        risk = FakeRiskModel()
        risk.spatial_risk_surface = Mock()
        reverse_scores = [False]
        def field(graph, *_):
            graph.graph["risk_field_version"] = "test-field"
            for u, v, data in graph.edges(data=True):
                red = (u, v) in {("A", "B"), ("B", "D")}
                score = .99 if red != reverse_scores[0] else .01
                distance = data["distance_m"]
                data.update(risk_field_version="test-field", risk_segment_normalized=score,
                    risk_level="alto" if red else "bajo", cost_exposure=distance * score,
                    red_m=distance if red else 0, orange_m=0, red_avoidable_m=distance if red else 0,
                    orange_avoidable_m=0, red_blocked=red, orange_blocked=False,
                    red_clearance_blocked=red, orange_clearance_blocked=False)
            return {"field": {"version": "test-field"}, "endpoint_red": False, "endpoint_orange": False}
        with patch("app.services.routing._build_osm_graph_base", side_effect=lambda *a, **k: graph_fixture()), \
                patch("app.services.routing.assign_heatmap_scores", side_effect=field), \
                patch("app.services.routing.get_google_traffic_service") as provider:
            provider.return_value.get_traffic.return_value = TrafficSnapshot(status="disabled")
            drive = generate_route_comparison((-12., -77.), (-12., -76.998), risk,
                                               mode="drive", routing_settings=RoutingSettings())
            walk = generate_route_comparison((-12., -77.), (-12., -76.998), risk,
                                              mode="walk", routing_settings=RoutingSettings())
            reverse_scores[0] = True
            changed = generate_route_comparison((-12., -77.), (-12., -76.998), risk,
                                                 mode="drive", routing_settings=RoutingSettings())
        self.assertEqual(drive["safe_route"]["distance_m"], 400)
        self.assertGreater(drive["safe_route"]["risk_score"], .9)
        self.assertGreater(drive["safe_route"]["red_distance_m"], 0)
        self.assertIsNone(drive["hotspot_policy"])
        self.assertFalse(drive["risk_used_for_routing"])
        self.assertFalse(drive["safe_route"]["risk_used_for_routing"])
        self.assertEqual(drive["parametros_a_star"]["beta_risk"], 0)
        self.assertIsNone(drive["parametros_a_star"]["penalizacion_rojo"])
        self.assertEqual(drive["safe_route"]["route"], changed["safe_route"]["route"])
        self.assertEqual(drive["safe_route"]["objective_cost"], changed["safe_route"]["objective_cost"])
        self.assertEqual([d["strategy"] for d in drive["diagnostico_beta"]], ["distancia_y_trafico"])
        self.assertTrue(walk["risk_used_for_routing"])
        self.assertEqual(walk["parametros_a_star"]["beta_risk"], 10)
        self.assertEqual(walk["safe_route"]["distance_m"], 420)
        self.assertEqual(walk["hotspot_policy"]["red"], "avoided")

    def run_mode(self, mode, settings=None):
        with patch("app.services.routing._build_osm_graph_base", return_value=graph_fixture()):
            return generate_route_comparison((-12., -77.), (-12., -76.998), FakeRiskModel(),
                                             mode=mode, routing_settings=settings or RoutingSettings())

    def test_walk_never_creates_google_client(self):
        with patch("app.services.routing.get_google_traffic_service") as provider:
            result = self.run_mode("walk")
        provider.assert_not_called()
        self.assertEqual(result["mode"], "walk")
        self.assertFalse(result["traffic"]["enabled"])
        self.assertEqual(result["traffic_layer"]["segments"], [])
        self.assertGreater(result["safe_route"]["duration_s"], 0)
        self.assertEqual(result["safe_route"]["distance_m"], 400)

    def test_google_timeout_still_produces_drive_route(self):
        with patch("app.services.routing.get_google_traffic_service") as factory:
            factory.return_value.get_traffic.return_value = TrafficSnapshot(status="timeout")
            result = self.run_mode("drive")
        self.assertEqual(result["traffic"]["status"], "timeout")
        self.assertFalse(result["traffic"]["enabled"])
        self.assertTrue(result["safe_route"]["route"])
        self.assertEqual(result["traffic"]["average_score"], 0)

    def test_traffic_changes_our_astar_route_instead_of_returning_google_polyline(self):
        snapshot = TrafficSnapshot((TrafficSpan((-12., -77.), (-12., -76.998), "TRAFFIC_JAM", 1),), "ok")
        settings = RoutingSettings(beta_risk=0, gamma_traffic=10)
        with patch("app.services.routing.get_google_traffic_service") as factory:
            factory.return_value.get_traffic.return_value = snapshot
            result = self.run_mode("drive", settings)
        self.assertEqual(result["traditional_route"]["distance_m"], 400)
        self.assertEqual(result["safe_route"]["distance_m"], 420)
        self.assertTrue(any(point["lat"] == -11.999 for point in result["safe_route"]["route"]))
        self.assertEqual(result["traditional_route"]["traffic"]["average_score"], 1)
        layer = result["traffic_layer"]
        self.assertTrue(layer["enabled"])
        self.assertEqual(layer["segments"][0]["state"], "TRAFFIC_JAM")
        self.assertEqual(len(layer["segments"][0]["coordinates"]), 2)
        factory.return_value.get_traffic.assert_called_once()

    def test_unknown_walk_risk_is_conservative_not_zero(self):
        risk = FakeRiskModel()
        risk.predict_point = Mock(side_effect=ValueError("No nearby exported prediction"))
        with patch("app.services.routing._build_osm_graph_base", return_value=graph_fixture()):
            result = generate_route_comparison((-12., -77.), (-12., -76.998), risk, mode="walk")
        self.assertTrue(all(s["riesgo_predicho"] == 1 and s["risk_prediction_source"] == "unavailable"
                            for s in result["safe_route"]["segments"]))


if __name__ == "__main__":
    unittest.main()
