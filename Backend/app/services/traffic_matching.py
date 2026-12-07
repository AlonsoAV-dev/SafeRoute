"""Asocia observaciones de cualquier proveedor a aristas OSM dirigidas."""
from __future__ import annotations

import logging
from math import cos, radians

import numpy as np
import shapely
from pyproj import Transformer
from shapely import LineString, STRtree

from app.services.google_traffic import TrafficSnapshot


LOGGER = logging.getLogger("uvicorn.error")
TO_METERS = Transformer.from_crs("EPSG:4326", "EPSG:32718", always_xy=True)


def assign_traffic_scores(graph, node_to_latlng, snapshot, mode, settings):
    rows = (list(graph.edges(keys=True, data=True)) if graph.is_multigraph()
            else [(u, v, 0, d) for u, v, d in graph.edges(data=True)])
    unknown = settings.traffic_unknown_score if mode == "drive" else 0.0
    for _, _, _, data in rows:
        data.update(traffic_score=unknown, traffic_known=False, traffic_coverage=0.0,
                    traffic_time_factor=1.0,
                    traffic_state="UNKNOWN" if mode == "drive" else "NOT_APPLICABLE")
    if mode == "drive" and snapshot.spans and rows:
        try:
            _match(rows, node_to_latlng, snapshot, settings)
        except Exception as error:
            LOGGER.warning("traffic_matching fallback=matching_failed type=%s", type(error).__name__)
            snapshot = TrafficSnapshot(status="matching_failed")
            for _, _, _, data in rows:
                data.update(traffic_score=unknown, traffic_known=False, traffic_coverage=0.0,
                            traffic_time_factor=1.0, traffic_state="UNKNOWN")
    matched = sum(data["traffic_known"] for _, _, _, data in rows)
    LOGGER.info("traffic_matching mode=%s matched_osm_edges=%s total_edges=%s status=%s",
                mode, matched, len(rows), snapshot.status)
    return {"enabled": mode == "drive" and snapshot.enabled and matched > 0,
            "provider": "Google Maps" if snapshot.enabled else None,
            "status": snapshot.status if mode == "drive" else "not_applicable",
            "cache_hit": snapshot.cache_hit, "fetched_at": snapshot.fetched_at,
            "matched_graph_segments": matched, "total_graph_segments": len(rows),
            "unknown_score": unknown, "coverage_scope": "requested_corridor_only",
            "duration_source": "local_estimate_with_categorical_slowdown" if mode == "drive" else "walking_speed_estimate"}


def _match(rows, node_to_latlng, snapshot, settings):
    traffic_lines = np.asarray([LineString([(span.start[1], span.start[0]), (span.end[1], span.end[0])])
                                for span in snapshot.spans], dtype=object)
    project = lambda xy: np.column_stack(TO_METERS.transform(xy[:, 0], xy[:, 1]))
    traffic_lines = shapely.transform(traffic_lines, project)
    tree = STRtree(traffic_lines)
    traffic_vectors = np.asarray([np.subtract(line.coords[-1], line.coords[0]) for line in traffic_lines])
    traffic_lengths = np.linalg.norm(traffic_vectors, axis=1)
    geometries = []
    for u, v, _, data in rows:
        start, end = node_to_latlng(u), node_to_latlng(v)
        geometry = data.get("geometry")
        coords = list(geometry.coords) if geometry is not None else [(start[1], start[0]), (end[1], end[0])]
        # Las geometrías GraphML pueden estar guardadas en el sentido opuesto.
        first = (coords[0][1] - start[0]) ** 2 + (coords[0][0] - start[1]) ** 2
        last = (coords[-1][1] - start[0]) ** 2 + (coords[-1][0] - start[1]) ** 2
        geometries.append(LineString(coords[::-1] if last < first else coords))
    lines = shapely.transform(np.asarray(geometries, dtype=object), project)
    lengths = shapely.length(lines)
    counts = np.clip(np.ceil(lengths / settings.traffic_sample_spacing_m).astype(int), 3, 256)
    owners = np.repeat(np.arange(len(rows)), counts)
    offsets = np.cumsum(counts) - counts
    distances = ((np.arange(len(owners)) - offsets[owners] + .5) / counts[owners]) * lengths[owners]
    selected_lines = lines[owners]
    points = shapely.line_interpolate_point(selected_lines, distances)
    before = shapely.line_interpolate_point(selected_lines, np.maximum(distances - 2, 0))
    after = shapely.line_interpolate_point(selected_lines, np.minimum(distances + 2, lengths[owners]))
    vectors = np.column_stack((shapely.get_x(after) - shapely.get_x(before),
                               shapely.get_y(after) - shapely.get_y(before)))
    pairs = tree.query(points, predicate="dwithin", distance=settings.traffic_match_distance_m)
    values = np.full(len(points), np.nan)
    states = np.full(len(points), "UNKNOWN", dtype=object)
    if pairs.size:
        samples, observations = pairs
        denominator = np.linalg.norm(vectors[samples], axis=1) * traffic_lengths[observations]
        similarity = np.divide(np.einsum("ij,ij->i", vectors[samples], traffic_vectors[observations]),
                               denominator, out=np.zeros(len(samples)), where=denominator > 0)
        valid = similarity >= cos(radians(settings.traffic_match_angle_degrees))
        samples, observations = samples[valid], observations[valid]
        separation = shapely.distance(points[samples], traffic_lines[observations])
        order = np.lexsort((separation, samples))
        samples, observations = samples[order], observations[order]
        _, first = np.unique(samples, return_index=True)
        for sample, observation in zip(samples[first], observations[first]):
            span = snapshot.spans[observation]
            values[sample], states[sample] = span.score, span.state
    for index, (_, _, _, data) in enumerate(rows):
        local = slice(offsets[index], offsets[index] + counts[index])
        scores = values[local]
        known = np.isfinite(scores)
        coverage = float(known.mean())
        if coverage < settings.traffic_min_coverage or not known.any():
            continue
        score = float(np.where(known, scores, settings.traffic_unknown_score).mean())
        known_states = states[local][known]
        state = "TRAFFIC_JAM" if "TRAFFIC_JAM" in known_states else "SLOW" if "SLOW" in known_states else "NORMAL"
        factors = [{"SLOW": settings.traffic_slow_time_factor, "TRAFFIC_JAM": settings.traffic_jam_time_factor}
                   .get(value, 1.0) for value in states[local]]
        data.update(traffic_score=score, traffic_known=True, traffic_coverage=coverage, traffic_state=state,
                    traffic_time_factor=float(np.mean(factors)))
