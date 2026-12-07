from typing import Literal
from math import isfinite

from pydantic import BaseModel, Field, field_validator


# Restringe las coordenadas a los rangos geográficos válidos.
class Coordinate(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)


# Define el contrato de la consulta de ruteo inicial.
class RouteRequest(BaseModel):
    origin: Coordinate
    destination: Coordinate
    turno: str = Field(default="noche")
    safety_weight: float = Field(default=4.0, ge=0.0, le=10.0)
    mode: Literal["walk", "drive"] = "drive"


# Describe los campos de un delito que pueden exponerse en la capa histórica.
class CrimePoint(BaseModel):
    id: int
    location: Coordinate
    turno: str
    tipo: str
    subtipo: str
    modalidad: str
    peso_delito: int
    distrito: str
    dia_semana: str


# Agrupa la geometría y las métricas generales de una ruta.
class RouteResponse(BaseModel):
    route: list[Coordinate]
    distance_km: float
    risk_score: float
    risk_level: str
    turno: str
    zones_considered: list[dict]
    mode: Literal["walk", "drive"] = "drive"
    distance_m: float
    duration_s: float
    traffic: dict


# Valida modelo, modo de riesgo, turno y parámetros admitidos por la consulta web.
class ApiRouteRequest(BaseModel):
    origin: tuple[float, float]
    destination: tuple[float, float]
    alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    datetime: str | None = None
    turno: Literal["madrugada", "manana", "tarde", "noche"] | None = None
    routePreference: Literal["safe", "fast"] = "safe"
    modelo_riesgo: Literal["auto", "random_forest", "xgboost", "lstm"] = "auto"
    beta: float | None = Field(default=None, ge=0.0, le=20.0)
    buffer_m: Literal[50, 100, 150, 200] = 200
    risk_mode: Literal["predicted", "historical", "hybrid"] = "predicted"
    mode: Literal["walk", "drive"] = "drive"

    @field_validator("origin", "destination")
    @classmethod
    def valid_coordinates(cls, point):
        lat, lng = point
        if not (isfinite(lat) and isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180):
            raise ValueError("Coordenadas fuera de rango")
        return point


# Describe los parámetros y el tiempo de cálculo de la consulta.
class ApiRouteMetrics(BaseModel):
    alpha: float
    calc_time_ms: float


class ApiRouteResponse(BaseModel):
    safe_route: RouteResponse
    traditional_route: RouteResponse
    metrics: ApiRouteMetrics


# Define la estructura de puntos utilizada por la capa de calor histórica.
class ApiHeatmapResponse(BaseModel):
    points: list[list[float]]


class ApiStatsResponse(BaseModel):
    model_accuracy: float
    segments_count: int
    prediction_period: str
    calc_time_ms: float
