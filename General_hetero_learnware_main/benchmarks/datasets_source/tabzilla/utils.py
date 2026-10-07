import os
import json
import pandas as pd


def get_datasets_meta_data(datasets_path, saved_dir_path, regenerate=False):
    saved_file_path = os.path.join(saved_dir_path, "datasets_metadata.json")
    if not os.path.exists(saved_file_path) or regenerate:
        # Initialize a list to store metadata information
        metadata_info = []

        # Walk through the datasets directory
        for root, dirs, files in os.walk(datasets_path):
            for file in files:
                # Check if the file is the metadata.json file
                if file == "metadata.json":
                    # Construct the full file path
                    full_path = os.path.join(root, file)
                    # Open and read the metadata.json file
                    with open(full_path, "r") as f:
                        metadata = json.load(f)
                        # Extract the required information
                        info = {
                            "name": metadata.get("name"),
                            "target_type": metadata.get("target_type"),
                            "num_classes": metadata.get("num_classes"),
                            "num_features": metadata.get("num_features"),
                            "num_instances": metadata.get("num_instances"),
                            "split_source": metadata.get("split_source"),
                            "cat_idx": metadata.get("cat_idx"),
                            "cat_dims": metadata.get("cat_dims"),
                        }
                        metadata_info.append(info)

        df = pd.DataFrame(metadata_info)
        df["task_type"] = df["target_type"].apply(
            lambda x: (
                "classification" if x in ["binary", "classification"] else "regression"
            )
        )

        sorted_df = (
            df.groupby("task_type")
            .apply(lambda x: x.sort_values("num_instances", ascending=True))
            .reset_index(drop=True)
        )

        csv_file_path = os.path.join(saved_dir_path, "datasets_metadata.csv")
        sorted_df.to_csv(csv_file_path, index=False)

        sorted_df.to_json(
            saved_file_path,
            orient="records",
            lines=True,
        )
    else:
        sorted_df = pd.read_json(saved_file_path, orient="records", lines=True)
    return sorted_df
