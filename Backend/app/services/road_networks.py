"""Red peatonal OSM real, independiente de la red vehicular de entrenamiento."""
from __future__ import annotations

import gzip
import hashlib
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from threading import Lock
from tempfile import TemporaryDirectory
from time import monotonic

import osmnx as ox
import requests


LOGGER = logging.getLogger("uvicorn.error")
DATA = Path(__file__).resolve().parents[2] / "data"
DOWNLOAD_LOCK = Lock()
PREPARED_GRAPH_LOCK = Lock()
USER_AGENT = "SafeRouteResearch/0.1 (academic pedestrian routing in Lima)"
TILE_DEGREES = 0.02


def load_walk_graph(origin, destination):
    prepared = Path(os.getenv("WALK_GRAPH_PATH", str(DATA / "red_peatonal_lima.graphml")))
    if prepared.exists():
        with PREPARED_GRAPH_LOCK:
            graph, (left, bottom, right, top) = _prepared_walk_graph(str(prepared.resolve()), prepared.stat().st_mtime_ns)
        if all(bottom <= lat <= top and left <= lon <= right for lat, lon in (origin, destination)):
            return graph
    if os.getenv("WALK_GRAPH_AUTO_DOWNLOAD", "true").lower() not in {"true", "1", "yes"}:
        raise ValueError("Falta la red peatonal OSM. Configura WALK_GRAPH_PATH o habilita su descarga.")
    # Un corredor por área, compartido entre consultas próximas. No convierte
    # la red drive a bidireccional: el filtro walk incluye pasos peatonales.
    latitude = round((origin[0] + destination[0]) / 2, 3)
    longitude = round((origin[1] + destination[1]) / 2, 3)
    span = math.hypot((origin[0] - destination[0]) * 111320,
                      (origin[1] - destination[1]) * 111320 * math.cos(math.radians(latitude)))
    radius = max(2000, math.ceil((span / 2 + 1500) / 1000) * 1000)
    if radius > float(os.getenv("WALK_MAX_CORRIDOR_RADIUS_M", "15000")):
        raise ValueError("El recorrido supera el corredor peatonal admitido. Usa una red peatonal preparada.")
    return _walk_corridor(latitude, longitude, radius)


@lru_cache(maxsize=1)
def _prepared_walk_graph(path, modified):
    del modified
    graph = ox.load_graphml(path)
    if graph.graph.get("travel_mode", "walk") != "walk":
        raise ValueError("WALK_GRAPH_PATH no contiene una red peatonal")
    longitudes, latitudes = zip(*((float(d["x"]), float(d["y"])) for _, d in graph.nodes(data=True)))
    return graph, (min(longitudes), min(latitudes), max(longitudes), max(latitudes))


@lru_cache(maxsize=3)
def _walk_corridor(latitude, longitude, radius):
    cache = DATA / "road_networks"
    path = cache / f"walk_{latitude:.3f}_{longitude:.3f}_{radius}.graphml"
    with DOWNLOAD_LOCK:
        if path.exists():
            return ox.load_graphml(path)
        # Solicitudes acotadas: OSMnx reintenta 429/504 internamente y puede
        # mantener la consulta esperando indefinidamente. No alterar sus settings
        # globales mientras otras solicitudes están calculando rutas.
        deadline = monotonic() + float(os.getenv("WALK_DOWNLOAD_BUDGET_SECONDS", "120"))
        bbox = ox.utils_geo.bbox_from_point((latitude, longitude), dist=radius)
        tiles = _walk_tiles(bbox, cache)
        if tiles and all(path.is_file() for _, _, path in tiles):
            try:
                return _local_walk_corridor(tuple(tiles))
            except (OSError, EOFError, ET.ParseError, ValueError) as error:
                LOGGER.warning("walk_graph cached_tiles_unavailable type=%s", type(error).__name__)
        LOGGER.info("walk_graph downloading_osm radius_m=%s", radius)
        try:
            root = _download_overpass_xml(bbox, deadline)
        except Exception as error:
            LOGGER.warning("walk_graph overpass_unavailable type=%s; trying_small_osm_extracts", type(error).__name__)
            try:
                root = _download_map_tiles(bbox, cache, deadline)
            except Exception as fallback_error:
                LOGGER.warning("walk_graph download_failed type=%s", type(fallback_error).__name__)
                raise ValueError("No se pudo obtener la red peatonal de esta zona. Comprueba la conexión y reintenta; "
                                 "las zonas ya descargadas siguen disponibles.") from None
        try:
            graph = _graph_from_walk_xml(root)
        except Exception as error:
            LOGGER.warning("walk_graph invalid_extract type=%s", type(error).__name__)
            raise ValueError("OSM no devolvió una red peatonal utilizable para esta zona.") from None
        graph.graph.update(walk_bbox=",".join(map(str, bbox)))
        _save_graph_atomic(graph, path)
        LOGGER.info("walk_graph ready nodes=%s edges=%s", graph.number_of_nodes(), graph.number_of_edges())
        return graph


def _request_xml(url, params, deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Se agotó el presupuesto de descarga peatonal")
    timeout = min(20., float(os.getenv("OSM_REQUEST_TIMEOUT_SECONDS", "60")), remaining)
    response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT},
                            timeout=(min(5., timeout), timeout))
    response.raise_for_status()
    root = ET.fromstring(response.content)
    if root.tag != "osm" or root.find("remark") is not None:
        raise ValueError("Respuesta OSM incompleta")
    return root


def _download_overpass_xml(bbox, deadline):
    from osmnx._overpass import _get_network_filter
    left, bottom, right, top = bbox
    query = (f'[out:xml][timeout:15];way{_get_network_filter("walk")}'
             f'({bottom},{left},{top},{right});(._;>;);out body;')
    url = os.getenv("OSM_OVERPASS_URL", "https://overpass-api.de/api").rstrip("/")
    root = _request_xml(f"{url}/interpreter", {"data": query}, deadline)
    # Algunos errores llegan con HTTP 200: no persistir una descarga vacía.
    if root.find("way") is None:
        raise ValueError("Overpass no devolvió caminos peatonales")
    return _filter_walk_xml(root)


def _walk_tiles(bbox, cache):
    from osmnx._overpass import _get_network_filter
    left, bottom, right, top = bbox
    xs = range(math.floor(left / TILE_DEGREES), math.ceil(right / TILE_DEGREES))
    ys = range(math.floor(bottom / TILE_DEGREES), math.ceil(top / TILE_DEGREES))
    filter_version = hashlib.sha256(_get_network_filter("walk").encode()).hexdigest()[:8]
    return [(x, y, cache / f"walk_tile_{filter_version}_{x}_{y}.osm.gz") for x in xs for y in ys]


def _download_map_tiles(bbox, cache, deadline):
    """Respaldo pequeño a la API de edición, nunca una descarga masiva de Lima.

    Guardar solo nodos/vías walk comprimidos. Unir IDs ANTES de simplificar
    evita cortar las conexiones peatonales en los bordes de las teselas.
    """
    tiles = _walk_tiles(bbox, cache)
    if len(tiles) > 16:
        raise ValueError("El respaldo OSM admite como máximo 16 extractos pequeños; usa un GraphML preparado")
    cache.mkdir(parents=True, exist_ok=True)
    return _merge_walk_tiles(tiles, deadline)


@lru_cache(maxsize=3)
def _local_walk_corridor(tiles):
    # Dos consultas con los mismos extractos comparten grafo, aunque cambien los puntos.
    graph = _graph_from_walk_xml(_merge_walk_tiles(tiles, 0, local_only=True))
    LOGGER.info("walk_graph reusing_cached_tiles count=%s nodes=%s", len(tiles), graph.number_of_nodes())
    return graph


def _merge_walk_tiles(tiles, deadline, *, local_only=False):
    merged = {"node": {}, "way": {}}
    for x, y, path in tiles:
        if path.exists():
            with gzip.open(path, "rb") as source:
                root = ET.parse(source).getroot()
        else:
            if local_only:
                raise FileNotFoundError(path)
            tile = (x * TILE_DEGREES, y * TILE_DEGREES,
                    (x + 1) * TILE_DEGREES, (y + 1) * TILE_DEGREES)
            LOGGER.info("walk_graph downloading_osm_tile x=%s y=%s", x, y)
            root = _filter_walk_xml(_request_xml("https://api.openstreetmap.org/api/0.6/map",
                                    {"bbox": ",".join(f"{v:.6f}" for v in tile)}, deadline))
            with TemporaryDirectory(dir=path.parent) as temporary:
                partial = Path(temporary) / path.name
                with gzip.open(partial, "wb") as output:
                    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
                os.replace(partial, path)
        for kind in merged:
            for element in root.findall(kind):
                merged[kind][element.attrib["id"]] = element
    root = ET.Element("osm", version="0.6", generator="SafeRoute merged walk extracts")
    for elements in merged.values():
        root.extend(elements.values())
    return root


def _filter_walk_xml(root):
    """Aplicar el filtro walk instalado, incluidos accesos y autopistas."""
    from osmnx._overpass import _get_network_filter
    network_filter = _get_network_filter("walk")
    clause_pattern = r'\["([^"]+)"(?:(~|!~|=|!=)"([^"]*)")?\]'
    clauses = re.findall(clause_pattern, network_filter)
    if not clauses or re.sub(clause_pattern, "", network_filter).strip():
        raise ValueError("No se pudo interpretar el filtro peatonal de OSMnx")
    selected, used = [], set()
    for way in root.findall("way"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
        def accepts(key, operator, value):
            actual = tags.get(key)
            if not operator:
                return actual is not None
            match = bool(re.search(value, actual or "")) if "~" in operator else actual == value
            return not match if operator.startswith("!") else match
        if all(accepts(*clause) for clause in clauses):
            selected.append(way)
            used.update(n.attrib["ref"] for n in way.findall("nd"))
    filtered = ET.Element("osm", version="0.6", generator="SafeRoute walk extract")
    nodes = {n.attrib["id"]: n for n in root.findall("node") if n.attrib["id"] in used}
    if used - nodes.keys():
        raise ValueError("Extracto OSM incompleto: faltan nodos de las vías")
    filtered.extend(nodes.values())
    filtered.extend(selected)
    return filtered


def _graph_from_walk_xml(root):
    from osmnx._overpass import _get_network_filter
    with TemporaryDirectory(prefix="saferoute_walk_") as temporary:
        path = Path(temporary) / "walk.osm"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        graph = ox.graph_from_xml(path, bidirectional=True, simplify=True, retain_all=True)
    if graph.number_of_edges() == 0:
        raise ValueError("Extracto OSM sin caminos peatonales")
    graph.graph.update(travel_mode="walk", network_filter=_get_network_filter("walk"),
                       source="OpenStreetMap XML extract")
    return graph


def _save_graph_atomic(graph, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        partial = Path(temporary) / destination.name
        ox.save_graphml(graph, partial)
        os.replace(partial, destination)


def prepare_walk_xml(source, destination):
    """Convertir un extracto OSM real a una red peatonal reutilizable."""
    graph = _graph_from_walk_xml(_filter_walk_xml(ET.parse(source).getroot()))
    _save_graph_atomic(graph, destination)
    return graph
