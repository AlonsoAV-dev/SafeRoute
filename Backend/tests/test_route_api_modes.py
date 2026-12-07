import importlib
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from app.schemas import ApiRouteRequest
from app.services.route_cache import RouteComparisonCache
from app.services.routing_config import RoutingSettings


class ApiModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Importar el contrato real sin cargar registros ni grafos de la tesis.
        with patch("app.services.preprocessing.load_crime_records", return_value=[]), \
                patch("app.services.routing.preload_road_network", return_value={}), \
                patch("app.services.risk_model.RiskModel") as model_class:
            model = model_class.return_value
            model.model_version = "test"
            model.model_info.return_value = {"key": "random_forest", "prediction_period": "2026-09"}
            model.spatial_risk_surface.return_value.field_config.return_value = {"version": "test"}
            cls.main = importlib.import_module("app.main")

    def setUp(self):
        self.main.route_comparison_cache = RouteComparisonCache()

    def request(self, mode="drive", preference="safe"):
        return ApiRouteRequest(origin=(-12., -77.), destination=(-12., -76.998), mode=mode,
                               routePreference=preference)

    def comparison(self, **kwargs):
        def route(distance):
            return {"route": [{"lat": -12., "lng": -77.}], "distance_m": distance,
                    "duration_s": distance, "risk_score": .2, "traffic": {"enabled": False}}
        return {"mode": kwargs["mode"], "safe_route": route(420), "traditional_route": route(400),
                "parametros_a_star": {"alpha": 1, "beta_ruta_segura": 10}}

    def test_mode_is_part_of_cache_key_and_coordinates_are_shared(self):
        with patch.object(self.main, "generate_route_comparison", side_effect=self.comparison) as generate, \
                patch.object(self.main.RoutingSettings, "from_env", return_value=RoutingSettings()):
            self.main.api_route_calculate(self.request("walk"))
            drive = self.main.api_route_calculate(self.request("drive"))
            walk = self.main.api_route_calculate(self.request("walk"))
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(walk["mode"], "walk")
        self.assertTrue(walk["metrics"]["cache_hit"])
        self.assertFalse(drive["metrics"]["cache_hit"])

    def test_active_google_traffic_is_not_kept_in_route_cache(self):
        settings = RoutingSettings(google_traffic_enabled=True)
        with patch.object(self.main, "generate_route_comparison", side_effect=self.comparison) as generate, \
                patch.object(self.main.RoutingSettings, "from_env", return_value=settings):
            self.main.api_route_calculate(self.request())
            result = self.main.api_route_calculate(self.request(preference="fast"))
        self.assertEqual(generate.call_count, 2)
        self.assertFalse(result["metrics"]["cache_hit"])
        self.assertEqual(result["distance_m"], 400)

    def test_mode_defaults_keep_walk_risk_and_allow_an_explicit_beta_override(self):
        with patch.object(self.main, "generate_route_comparison", side_effect=self.comparison) as generate, \
                patch.object(self.main.RoutingSettings, "from_env", return_value=RoutingSettings()):
            self.main.api_route_calculate(self.request("drive"))
            self.main.api_route_calculate(self.request("walk"))
            self.main.api_route_calculate(self.request("drive").model_copy(update={"beta": 3}))
        self.assertEqual([call.kwargs["beta"] for call in generate.call_args_list], [0, 10, 3])

    def test_invalid_mode_and_coordinates_are_rejected(self):
        with self.assertRaises(ValidationError):
            self.request("bicycle")
        for point in ((91., 0.), (0., 181.), (float("nan"), 0.)):
            with self.subTest(point=point), self.assertRaises(ValidationError):
                ApiRouteRequest(origin=point, destination=(-12., -77.))
