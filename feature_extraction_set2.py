
from pathlib import Path
import pandas as pd

from dataset_tools.prepare_data import load_design_graphs
from dataset_tools.data import (
    load_synthesis_statistics,
    load_recipe_table,
    build_split,
)
from feature_extraction import extract_graph_features


def main():

    output_dir = Path("features_set2")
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

    # Important: use the official set2 split
    data = build_split("set2", stats)

    for role in ["train", "val", "test"]:

        design_indices = getattr(
            data, f"{role}_design"
        ).tolist()

        syn_ids = getattr(
            data, f"{role}_syn"
        ).tolist()

        labels = getattr(
            data, f"{role}_y"
        ).tolist()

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

            # One-hot encoding for 20 operation codes
            operation_codes = recipes[syn_id].tolist()

            for position, code in enumerate(operation_codes):
                for category in range(7):
                    row[f"op_{position}_{category}"] = int(
                        code == category
                    )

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

    print("\nSet2 feature extraction completed!")


if __name__ == "__main__":
    main()
