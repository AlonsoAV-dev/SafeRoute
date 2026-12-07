"""Google aporta observaciones de tráfico; sus rutas nunca sustituyen a A*."""
from __future__ import annotations

import json
import logging
import socket
from math import isfinite
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from time import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.services.route_cache import RouteComparisonCache
from app.services.routing_config import RoutingSettings


LOGGER = logging.getLogger("uvicorn.error")
ENDPOINT = "https://routes.googleapis.com/directions/v2:computeRoutes"
STATES = frozenset({"NORMAL", "SLOW", "TRAFFIC_JAM"})


@dataclass(frozen=True)
class TrafficSpan:
    start: tuple[float, float]  # lat, lng
    end: tuple[float, float]
    state: str
    score: float


@dataclass(frozen=True)
class TrafficSnapshot:
    spans: tuple[TrafficSpan, ...] = ()
    status: str = "disabled"
    cache_hit: bool = False
    fetched_at: str | None = None

    @property
    def enabled(self):
        return bool(self.spans)

    def map_layer(self, mode):
        """Intervalos observados para dibujar tráfico sin sustituir rutas de A*."""
        segments = []
        if mode == "drive":
            for span in self.spans:
                start = {"lat": span.start[0], "lng": span.start[1]}
                end = {"lat": span.end[0], "lng": span.end[1]}
                if (segments and segments[-1]["state"] == span.state
                        and segments[-1]["score"] == span.score
                        and segments[-1]["coordinates"][-1] == start):
                    segments[-1]["coordinates"].append(end)
                else:
                    segments.append({"state": span.state, "score": span.score, "coordinates": [start, end]})
        return {"enabled": bool(segments), "provider": "Google Maps" if segments else None,
                "status": self.status if mode == "drive" else "not_applicable",
                "fetched_at": self.fetched_at if segments else None,
                "coverage_scope": "requested_corridor_only", "segments": segments}


class TrafficUnavailable(Exception):
    """Código controlado: no contiene la clave, URL ni cuerpo de respuesta."""


def decode_polyline(encoded):
    points, latitude, longitude, index = [], 0, 0, 0
    while index < len(encoded):
        delta = []
        for _ in range(2):
            value, shift = 0, 0
            while True:
                if index >= len(encoded) or shift > 30:
                    raise ValueError("Polyline incompleta")
                digit = ord(encoded[index]) - 63
                index += 1
                if not 0 <= digit <= 63:
                    raise ValueError("Polyline inválida")
                value |= (digit & 31) << shift
                shift += 5
                if digit < 32:
                    break
            delta.append(~(value >> 1) if value & 1 else value >> 1)
        latitude += delta[0]
        longitude += delta[1]
        point = (latitude / 1e5, longitude / 1e5)
        if abs(point[0]) > 90 or abs(point[1]) > 180 or len(points) > 100000:
            raise ValueError("Coordenada de polyline inválida")
        points.append(point)
    return points


class GoogleTrafficService:
    def __init__(self, settings: RoutingSettings, transport=None, clock=time):
        self.settings = settings
        self.transport = transport or self._post
        self.clock = clock
        self.cache = RouteComparisonCache(max_entries=128,
                                          ttl_seconds=settings.google_traffic_cache_ttl_seconds)

    def get_traffic(self, origin, destination):
        if not self.settings.google_traffic_enabled:
            return TrafficSnapshot(status="disabled")
        if not self.settings.google_maps_api_key:
            LOGGER.info("google_traffic fallback=missing_key")
            return TrafficSnapshot(status="missing_key")
        key = (*[round(float(value), 4) for point in (origin, destination) for value in point],
               int(self.clock() // 3600))
        try:
            if self.settings.google_traffic_cache_ttl_seconds > 0:
                snapshot, hit = self.cache.get_or_compute(key, lambda: self._fetch(origin, destination))
            else:
                snapshot, hit = self._fetch(origin, destination), False
            LOGGER.info("google_traffic cache=%s intervals=%s", "hit" if hit else "miss", len(snapshot.spans))
            return replace(snapshot, cache_hit=hit)
        except TrafficUnavailable as error:
            LOGGER.warning("google_traffic fallback=%s", error.args[0])
            return TrafficSnapshot(status=error.args[0])
        except Exception as error:
            # El proveedor es opcional incluso ante respuestas inesperadas.
            LOGGER.warning("google_traffic fallback=provider_unavailable type=%s", type(error).__name__)
            return TrafficSnapshot(status="provider_unavailable")

    def _fetch(self, origin, destination):
        def waypoint(point):
            return {"location": {"latLng": {"latitude": point[0], "longitude": point[1]}}}
        body = {"origin": waypoint(origin), "destination": waypoint(destination),
                "travelMode": "DRIVE", "routingPreference": "TRAFFIC_AWARE",
                "extraComputations": ["TRAFFIC_ON_POLYLINE"],
                "polylineQuality": "HIGH_QUALITY", "polylineEncoding": "ENCODED_POLYLINE",
                "computeAlternativeRoutes": False}
        LOGGER.info("google_traffic request provider=google_routes alternatives=false")
        try:
            response = self.transport(body)
        except (TimeoutError, socket.timeout):
            raise TrafficUnavailable("timeout") from None
        except HTTPError as error:
            raise TrafficUnavailable("quota_exceeded" if error.code == 429 else f"http_{error.code}") from None
        except URLError:
            raise TrafficUnavailable("network_error") from None
        except (ValueError, TypeError, KeyError, IndexError):
            raise TrafficUnavailable("invalid_response") from None
        try:
            return self._parse_response(response)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise TrafficUnavailable("invalid_response") from None

    def _parse_response(self, response):
        routes = response.get("routes")
        if not routes:
            raise TrafficUnavailable("no_routes")
        route = routes[0]
        polyline = route.get("polyline", {})
        if polyline.get("encodedPolyline"):
            points = decode_polyline(polyline["encodedPolyline"])
        else:
            points = [(float(lat), float(lng)) for lng, lat, *_ in
                      polyline.get("geoJsonLinestring", {}).get("coordinates", [])]
        if len(points) < 2 or any(not (isfinite(lat) and isfinite(lng) and abs(lat) <= 90 and abs(lng) <= 180)
                                  for lat, lng in points):
            raise TrafficUnavailable("invalid_response")
        intervals = route.get("travelAdvisory", {}).get("speedReadingIntervals", [])
        spans = []
        for interval in intervals:
            state = interval.get("speed")
            if state not in STATES:
                continue
            start = int(interval.get("startPolylinePointIndex", 0))
            end = int(interval["endPolylinePointIndex"])
            if not 0 <= start < end < len(points):
                raise TrafficUnavailable("invalid_response")
            # [start,end) indexa los pequeños segmentos: el último une end-1 con end.
            spans.extend(TrafficSpan(points[i], points[i + 1], state, self.settings.traffic_score(state))
                         for i in range(start, end) if points[i] != points[i + 1])
        if not spans:
            raise TrafficUnavailable("no_intervals")
        return TrafficSnapshot(tuple(spans), "ok", fetched_at=datetime.now(timezone.utc).isoformat())

    def _post(self, body):
        request = Request(ENDPOINT, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", "X-Goog-Api-Key": self.settings.google_maps_api_key,
            "X-Goog-FieldMask": "routes.polyline.encodedPolyline,routes.travelAdvisory.speedReadingIntervals",
        })
        with urlopen(request, timeout=self.settings.google_timeout_seconds) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise TrafficUnavailable("invalid_response")
        return json.loads(raw)


@lru_cache(maxsize=2)
def get_google_traffic_service(settings):
    return GoogleTrafficService(settings)
