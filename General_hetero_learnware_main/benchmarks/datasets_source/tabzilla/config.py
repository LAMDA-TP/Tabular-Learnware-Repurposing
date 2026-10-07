import os

ROOT_DIR = os.path.abspath(os.path.join(__file__, ".."))
DATASET_DIR = os.path.join(ROOT_DIR, "datasets")
META_DATA_DIR = os.path.join(ROOT_DIR, "datasets_metadata")

for dir in [DATASET_DIR, META_DATA_DIR]:
    if not os.path.exists(dir):
        os.makedirs(dir)
