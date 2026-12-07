"""Preparar un GraphML peatonal sin depender de una consulta Overpass.

Uso: .venv/Scripts/python tools/preparar_red_peatonal_xml.py extracto.osm salida.graphml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Backend"))
from app.services.road_networks import prepare_walk_xml


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    graph = prepare_walk_xml(args.source, args.destination)
    print(f"Red peatonal preparada: {graph.number_of_nodes()} nodos, {graph.number_of_edges()} aristas")
