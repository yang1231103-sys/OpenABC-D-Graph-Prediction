
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import torch

from dataset_tools.prepare_data import load_design_graphs
from dataset_tools.data import (
    load_synthesis_statistics,
    load_recipe_table,
    build_split,
)


def extract_graph_features(graph):
    """Extract structural features from one AIG graph."""

    node_type = graph["node_type"].cpu().numpy()
    edge_index = graph["edge_index"].cpu().numpy()
    edge_type = graph["edge_type"].cpu().numpy()
    ninv = graph["ninv"].cpu().numpy()

    num_nodes = len(node_type)
    num_edges = edge_index.shape[1]

    # Degree statistics
    row0_degree = np.bincount(edge_index[0], minlength=num_nodes)
    row1_degree = np.bincount(edge_index[1], minlength=num_nodes)
    total_degree = row0_degree + row1_degree

    features = {
        "node_count": num_nodes,
        "edge_count": num_edges,
        "average_degree": float(total_degree.mean()),
        "maximum_degree": int(total_degree.max()),
        "row0_degree_mean": float(row0_degree.mean()),
        "row1_degree_mean": float(row1_degree.mean()),
        "maximum_row0_degree": int(row0_degree.max()),
        "maximum_row1_degree": int(row1_degree.max()),
        "inverted_edge_count": int((edge_type == 1).sum()),
        "normal_edge_count": int((edge_type == 0).sum()),
        "ninv_sum": int(ninv.sum()),
        "ninv_max": int(ninv.max()),
    }

    # Count each node category without assuming its meaning
    for category in np.unique(node_type):
        features[f"node_type_{category}_count"] = int(
            (node_type == category).sum()
        )

    # DAG longest path using topological sorting
    adjacency = [[] for _ in range(num_nodes)]
    indegree = np.zeros(num_nodes, dtype=np.int64)

    for u, v in zip(edge_index[0], edge_index[1]):
        adjacency[u].append(v)
        indegree[v] += 1

    queue = deque(np.where(indegree == 0)[0].tolist())
    depth = np.zeros(num_nodes, dtype=np.int64)
    visited = 0

    while queue:
        u = queue.popleft()
        visited += 1

        for v in adjacency[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indegree[v] -= 1

            if indegree[v] == 0:
                queue.append(v)

    if visited != num_nodes:
        raise ValueError("Graph contains a cycle; expected a DAG.")

    features["dag_longest_path"] = int(depth.max())

    return features


def main():
    output_dir = Path("features")
    output_dir.mkdir(exist_ok=True)

    print("Loading OpenABC-D graphs...")
    graphs = load_design_graphs()

    print("Extracting graph features...")
    graph_features = {
        design: extract_graph_features(graph)
        for design, graph in graphs.items()
    }

    print("Loading synthesis data...")
    stats = load_synthesis_statistics()
    recipes = load_recipe_table()

    # Use the official set1 split
    data = build_split("set1", stats)

    for role in ["train", "val", "test"]:
        design_indices = getattr(data, f"{role}_design").tolist()
        syn_ids = getattr(data, f"{role}_syn").tolist()
        labels = getattr(data, f"{role}_y").tolist()

        rows = []

        for design_idx, syn_id, label in zip(
            design_indices, syn_ids, labels
        ):
            design = data.designs[design_idx]

            row = {
                "design": design,
                "syn_id": syn_id,
                **graph_features[design],
            }

            # 20 operation codes, each represented by one-hot encoding
            operation_codes = recipes[syn_id].tolist()

            for position, code in enumerate(operation_codes):
                for category in range(7):
                    row[f"op_{position}_{category}"] = int(
                        code == category
                    )

            # Original AND count and normalized target
            row["and_count"] = stats[design][0][syn_id]
            row["label"] = label

            rows.append(row)

        frame = pd.DataFrame(rows)
        output_path = output_dir / f"{role}.csv"
        frame.to_csv(output_path, index=False)

        print(
            f"{role}: {len(frame)} samples, "
            f"{len(frame.columns)} columns -> {output_path}"
        )

    print("\nFeature extraction completed!")


if __name__ == "__main__":
    main()
