import os
import xml.etree.ElementTree as ET
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import networkx as nx
import numpy as np
from sklearn.neighbors import BallTree

from app.services import road_networks
from app.services.routing import _snap_walk_nodes, EARTH_RADIUS_M


def walk_xml(first=1, second=2, way=10):
    return ET.fromstring(f'''<osm version="0.6" generator="test">
    <node id="{first}" lat="-12" lon="{-77 + first * .0001}" version="1"/>
    <node id="{second}" lat="-12" lon="{-77 + second * .0001}" version="1"/>
    <way id="{way}" version="1"><nd ref="{first}"/><nd ref="{second}"/>
    <tag k="highway" v="footway"/></way></osm>''')


class WalkNetworkTests(unittest.TestCase):
    def tearDown(self):
        road_networks._walk_corridor.cache_clear()
        road_networks._local_walk_corridor.cache_clear()
        road_networks._prepared_walk_graph.cache_clear()

    def test_download_uses_walk_network_and_reuses_the_corridor(self):
        with TemporaryDirectory() as directory, patch.object(road_networks, "DATA", Path(directory)), \
                patch.dict(os.environ, {"WALK_GRAPH_PATH": str(Path(directory) / "missing.graphml"),
                                        "WALK_GRAPH_AUTO_DOWNLOAD": "true"}), \
                patch.object(road_networks, "_download_overpass_xml", return_value=walk_xml()) as download:
            first = road_networks.load_walk_graph((-12., -77.), (-12., -76.999))
            second = road_networks.load_walk_graph((-12., -77.), (-12., -76.999))
            road_networks._walk_corridor.cache_clear()
            persisted = road_networks.load_walk_graph((-12., -77.), (-12., -76.999))
        self.assertIs(first, second)
        self.assertEqual(first.graph["travel_mode"], "walk")
        self.assertEqual(download.call_count, 1)
        self.assertEqual(set(persisted.edges), set(first.edges))

    def test_overpass_failure_automatically_uses_small_osm_extracts(self):
        with TemporaryDirectory() as directory, patch.object(road_networks, "DATA", Path(directory)), \
                patch.object(road_networks, "_download_overpass_xml", side_effect=TimeoutError), \
                patch.object(road_networks, "_download_map_tiles", return_value=walk_xml()) as fallback:
            graph = road_networks._walk_corridor(-12., -77., 2000)
        self.assertTrue(graph.has_edge(1, 2))
        self.assertTrue(graph.has_edge(2, 1))
        fallback.assert_called_once()

    def test_tiles_merge_shared_nodes_before_simplifying_and_reuse_offline(self):
        bbox = (-77., -12., -76.97, -11.99)  # dos teselas contiguas
        with TemporaryDirectory() as directory, \
                patch.object(road_networks, "_request_xml", side_effect=[walk_xml(), walk_xml(2, 3, 11)]) as download:
            root = road_networks._download_map_tiles(bbox, Path(directory), float("inf"))
            graph = road_networks._graph_from_walk_xml(root)
            root_offline = road_networks._download_map_tiles(bbox, Path(directory), 0)
        self.assertEqual(download.call_count, 2)
        self.assertEqual(len(root_offline.findall("node")), 3)
        self.assertTrue(nx.has_path(graph, 1, 3))
        self.assertTrue(nx.has_path(graph, 3, 1))

    def test_new_corridor_with_complete_local_tiles_skips_overpass(self):
        bbox = (-77., -12., -76.97, -11.99)
        with TemporaryDirectory() as directory, patch.object(road_networks, "DATA", Path(directory)), \
                patch.object(road_networks.ox.utils_geo, "bbox_from_point", return_value=bbox), \
                patch.object(road_networks, "_request_xml", side_effect=[walk_xml(), walk_xml(2, 3, 11)]) as download, \
                patch.object(road_networks, "_download_overpass_xml") as overpass:
            road_networks._download_map_tiles(bbox, Path(directory) / "road_networks", float("inf"))
            graph = road_networks._walk_corridor(-12., -77., 2000)
            nearby = road_networks._walk_corridor(-12.001, -77.001, 2000)
        overpass.assert_not_called()
        self.assertEqual(download.call_count, 2)
        self.assertIs(nearby, graph)
        self.assertTrue(nx.has_path(graph, 1, 3))

    def test_failure_does_not_leave_a_corrupt_graph_cache(self):
        with TemporaryDirectory() as directory, patch.object(road_networks, "DATA", Path(directory)), \
                patch.object(road_networks, "_download_overpass_xml", side_effect=TimeoutError), \
                patch.object(road_networks, "_download_map_tiles", side_effect=TimeoutError):
            with self.assertRaisesRegex(ValueError, "Comprueba la conexión"):
                road_networks._walk_corridor(-12., -77., 2000)
            self.assertEqual(list(Path(directory).rglob("*.graphml")), [])

    def test_download_budget_and_large_fallback_stop_without_more_requests(self):
        with patch.object(road_networks.requests, "get") as request:
            with self.assertRaises(TimeoutError):
                road_networks._request_xml("https://api.openstreetmap.org/api/0.6/map", {}, 0)
            with self.assertRaisesRegex(ValueError, "16 extractos"):
                road_networks._download_map_tiles((-77.2, -12.2, -77., -12.), Path("unused"), float("inf"))
        request.assert_not_called()

    def test_incomplete_osm_response_is_rejected(self):
        root = walk_xml()
        root.remove(root.find("node"))
        with self.assertRaisesRegex(ValueError, "incompleto"):
            road_networks._filter_walk_xml(root)

    def test_missing_walk_network_never_silently_reuses_drive(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "WALK_GRAPH_PATH": str(Path(directory) / "missing.graphml"), "WALK_GRAPH_AUTO_DOWNLOAD": "false"}), \
                patch.object(road_networks.ox, "graph_from_point") as download:
            with self.assertRaisesRegex(ValueError, "red peatonal"):
                road_networks.load_walk_graph((-12., -77.), (-12., -76.999))
        download.assert_not_called()

    def test_prepared_network_is_used_only_inside_its_coverage(self):
        graph = nx.MultiDiGraph(travel_mode="walk")
        graph.add_node(1, y=-12.01, x=-77.01)
        graph.add_node(2, y=-11.99, x=-76.99)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "walk.graphml"
            path.touch()
            with patch.dict(os.environ, {"WALK_GRAPH_PATH": str(path), "WALK_GRAPH_AUTO_DOWNLOAD": "false"}), \
                    patch.object(road_networks.ox, "load_graphml", return_value=graph):
                self.assertIs(road_networks.load_walk_graph((-12., -77.), (-12., -76.999)), graph)
                with self.assertRaisesRegex(ValueError, "red peatonal"):
                    road_networks.load_walk_graph((-12.1, -77.), (-12., -76.999))

    def test_osm_xml_keeps_walkways_and_excludes_motorways_and_private_access(self):
        xml = '''<osm version="0.6" generator="test">
        <node id="1" lat="-12.0" lon="-77.0" version="1"/>
        <node id="2" lat="-12.0" lon="-76.999" version="1"/>
        <node id="3" lat="-12.0" lon="-76.998" version="1"/>
        <node id="4" lat="-12.0" lon="-76.997" version="1"/>
        <way id="10" version="1"><nd ref="1"/><nd ref="2"/>
          <tag k="highway" v="footway"/></way>
        <way id="11" version="1"><nd ref="2"/><nd ref="3"/>
          <tag k="highway" v="motorway"/></way>
        <way id="12" version="1"><nd ref="3"/><nd ref="4"/>
          <tag k="highway" v="path"/><tag k="access" v="private"/></way>
        </osm>'''
        with TemporaryDirectory() as directory:
            source, target = Path(directory) / "input.osm", Path(directory) / "walk.graphml"
            source.write_text(xml, encoding="utf-8")
            graph = road_networks.prepare_walk_xml(source, target)
            self.assertTrue(target.exists())
        self.assertEqual(set(graph.nodes), {1, 2})
        self.assertTrue(graph.has_edge(1, 2))
        self.assertTrue(graph.has_edge(2, 1))
        self.assertEqual(graph.graph["travel_mode"], "walk")

    def test_walk_snapping_avoids_a_nearer_but_isolated_path(self):
        graph = nx.MultiDiGraph()
        points = [(-12., -77.), (-12., -76.9996), (-12., -76.998)]
        for node, component in enumerate((1, 0, 0)):
            graph.add_node(node, walk_component=component)
        tree = BallTree(np.radians(points), metric="haversine")
        distances, indices = _snap_walk_nodes(graph, (0, 1, 2), tree, points[0], points[2])
        self.assertEqual(indices.tolist(), [[1], [2]])
        self.assertLess(float(distances.max()) * EARTH_RADIUS_M, 250)

    def test_walk_snapping_rejects_disconnected_components_without_a_nearby_connection(self):
        graph = nx.MultiDiGraph()
        graph.add_node(0, walk_component=0)
        graph.add_node(1, walk_component=1)
        points = [(-12., -77.), (-12., -76.99)]
        tree = BallTree(np.radians(points), metric="haversine")
        with self.assertRaisesRegex(ValueError, "red peatonal conectada"):
            _snap_walk_nodes(graph, (0, 1), tree, *points)
