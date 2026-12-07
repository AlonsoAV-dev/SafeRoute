"""Configuración compartida por el API, A* y los proveedores de tráfico."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class RoutingSettings:
    alpha_distance: float = 1.0
    beta_risk: float = 10.0
    drive_beta_risk: float = 0.0
    gamma_traffic: float = 2.0
    delta_risk_traffic: float = 0.0
    distance_normalization_m: float = 1000.0
    walk_speed_kmh: float = 4.8
    walk_unknown_risk_score: float = 1.0
    drive_speed_kmh: float = 25.0
    traffic_normal_score: float = 0.0
    traffic_slow_score: float = 0.5
    traffic_jam_score: float = 1.0
    traffic_unknown_score: float = 0.0
    traffic_slow_time_factor: float = 1.5
    traffic_jam_time_factor: float = 3.0
    traffic_match_distance_m: float = 25.0
    traffic_match_angle_degrees: float = 40.0
    traffic_min_coverage: float = 0.6
    traffic_sample_spacing_m: float = 15.0
    google_timeout_seconds: float = 5.0
    # La licencia estándar no autoriza caché general de tráfico ni su uso con OSM.
    google_traffic_enabled: bool = False
    google_traffic_cache_ttl_seconds: float = 0.0
    google_maps_api_key: str = field(default="", repr=False)

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (float, int)) and not isinstance(value, bool) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Configuración inválida: {item.name}")
        for name in ("distance_normalization_m", "walk_speed_kmh", "drive_speed_kmh",
                     "google_timeout_seconds", "traffic_sample_spacing_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} debe ser positivo")
        for name in ("walk_unknown_risk_score", "traffic_normal_score", "traffic_slow_score", "traffic_jam_score",
                     "traffic_unknown_score", "traffic_min_coverage"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} debe estar entre 0 y 1")
        if self.traffic_match_angle_degrees > 90:
            raise ValueError("El ángulo de asociación debe estar entre 0 y 90 grados")
        if min(self.traffic_slow_time_factor, self.traffic_jam_time_factor) < 1:
            raise ValueError("Los factores de congestión no pueden acelerar la ruta")

    @classmethod
    def from_env(cls):
        defaults = cls()
        values = {}
        for item in fields(cls):
            raw = os.getenv(item.name.upper())
            if raw is None:
                continue
            default = getattr(defaults, item.name)
            values[item.name] = (raw.lower() in {"true", "1", "yes"} if isinstance(default, bool)
                                 else float(raw) if isinstance(default, float) else raw)
        return cls(**values)

    def traffic_score(self, state: str) -> float:
        return {"NORMAL": self.traffic_normal_score, "SLOW": self.traffic_slow_score,
                "TRAFFIC_JAM": self.traffic_jam_score}.get(state, self.traffic_unknown_score)

    def beta_for_mode(self, mode):
        return self.drive_beta_risk if mode == "drive" else self.beta_risk


def normalized_edge_cost(distance_m, risk_score, traffic_score, mode, settings, *, beta=None,
                         normalization_m=None):
    """Costo aditivo e invariante al dividir una calle en más aristas.

    Los scores son 0..1. Se integra su exposición por longitud normalizada,
    en vez de cobrar una penalización fija por cada fragmento del grafo.
    """
    if mode not in {"walk", "drive"}:
        raise ValueError("Modo de desplazamiento no soportado")
    risk = min(1.0, max(0.0, float(risk_score)))
    traffic = min(1.0, max(0.0, float(traffic_score))) if mode == "drive" else 0.0
    distance = max(0.0, float(distance_m)) / (normalization_m or settings.distance_normalization_m)
    return distance * (settings.alpha_distance + (settings.beta_for_mode(mode) if beta is None else beta) * risk
                       + settings.gamma_traffic * traffic + settings.delta_risk_traffic * risk * traffic)
