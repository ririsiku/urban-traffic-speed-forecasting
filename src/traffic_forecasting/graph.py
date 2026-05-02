"""Highway network graph utilities."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .data import normalize_hyphen

# Directed road-network definition from the original research code.
# Edges are symmetrized when building the adjacency matrix.
# Distance values are retained for documentation but the default adjacency uses connectivity.
ROAD_NETWORK_EDGES: list[tuple[str, str, int]] = [
    # C1 main ring
    ("00-01-01", "00-01-34", 170), ("00-01-34", "00-01-33", 800),
    ("00-01-33", "00-01-32", 10), ("00-01-32", "00-01-31", 430),
    ("00-01-31", "00-01-30", 340), ("00-01-30", "00-01-29", 540),
    ("00-01-29", "00-01-28", 30), ("00-01-28", "00-01-27", 430),
    ("00-01-27", "00-01-26", 1020), ("00-01-26", "00-01-25", 440),
    ("00-01-25", "00-01-24", 620), ("00-01-24", "00-01-23", 480),
    ("00-01-23", "00-01-22", 860), ("00-01-22", "00-01-21", 200),
    ("00-01-21", "00-01-20", 460), ("00-01-20", "00-01-19", 630),
    ("00-01-19", "00-01-18", 190), ("00-01-18", "00-01-17", 800),
    ("00-01-17", "00-01-16", 550), ("00-01-16", "00-01-15", 610),
    ("00-01-15", "00-01-14", 220), ("00-01-14", "00-01-13", 830),
    ("00-01-13", "00-01-12", 550), ("00-01-12", "00-01-11", 490),
    ("00-01-11", "00-01-10", 470), ("00-01-10", "00-01-09", 20),
    ("00-01-09", "00-01-08", 350), ("00-01-08", "00-01-07", 540),
    ("00-01-07", "00-01-06", 110), ("00-01-06", "00-01-05", 600),
    ("00-01-05", "00-01-04", 40), ("00-01-04", "00-01-03", 80),
    ("00-01-03", "00-01-02", 190), ("00-01-02", "00-01-01", 100),

    # R1 Haneda
    ("00-01-15", "01-02-02", 400), ("01-02-02", "01-02-03", 350),
    ("01-02-03", "01-02-04", 840), ("01-01-04", "01-01-03", 800),
    ("01-01-03", "01-01-01", 320), ("01-01-01", "00-01-13", 250),

    # R2 Meguro
    ("00-01-19", "02-02-02", 210), ("02-02-02", "02-02-03", 990),
    ("02-02-03", "02-02-04", 720), ("02-01-04", "02-01-03", 800),
    ("02-01-03", "02-01-01", 940), ("02-01-01", "00-01-17", 100),

    # R3 Shibuya
    ("00-01-22", "03-02-02", 230), ("03-02-02", "03-02-03", 1010),
    ("03-02-03", "03-02-04", 640), ("03-01-04", "03-01-03", 690),
    ("03-01-03", "03-01-01", 920), ("03-01-01", "00-01-20", 130),

    # R4 Shinjuku
    ("00-01-26", "04-02-02", 560), ("04-02-02", "04-02-03", 660),
    ("04-02-03", "04-02-04", 570), ("04-01-04", "04-01-03", 300),
    ("04-01-03", "04-01-01", 720), ("04-01-01", "00-01-24", 390),

    # R5 Ikebukuro
    ("00-01-30", "05-02-02", 200), ("05-02-02", "05-02-03", 210),
    ("05-02-03", "05-02-05", 830), ("05-01-05", "05-01-04", 780),
    ("05-01-04", "05-01-01", 200), ("05-01-01", "00-01-28", 550),

    # R6 Mukojima
    ("00-01-05", "06-02-02", 330), ("06-02-02", "06-02-03", 390),
    ("06-01-03", "06-01-01", 560), ("06-01-01", "00-01-02", 390),

    # Yaesu spur
    ("90-01-04", "90-01-03", 250), ("90-01-03", "90-01-02", 460),
    ("90-01-02", "90-01-01", 50), ("90-01-01", "00-01-32", 480),
]


def traffic_col_to_node_id(column_name: str) -> str:
    """Convert a traffic column name such as ``00-01-01_V`` to a node id."""
    return normalize_hyphen(column_name).replace("_V", "")


def build_highway_adjacency(
    traffic_columns: Sequence[str],
    add_self_loops: bool = True,
) -> tuple[list[str], np.ndarray, int]:
    """Build a symmetric, degree-normalized adjacency matrix.

    Returns node ids, adjacency matrix and the number of matched road-network edges.
    """
    node_ids = [traffic_col_to_node_id(c) for c in traffic_columns]
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    num_nodes = len(node_ids)
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    matched_edges = 0
    for from_node, to_node, _distance in ROAD_NETWORK_EDGES:
        if from_node in node_to_idx and to_node in node_to_idx:
            i = node_to_idx[from_node]
            j = node_to_idx[to_node]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
            matched_edges += 1

    if add_self_loops:
        np.fill_diagonal(adj, 1.0)

    degree = adj.sum(axis=1)
    inv_sqrt = np.power(degree, -0.5, where=degree > 0)
    inv_sqrt[degree == 0] = 0.0
    adj_norm = np.diag(inv_sqrt) @ adj @ np.diag(inv_sqrt)
    return node_ids, adj_norm.astype(np.float32), matched_edges
