import os

ROOT_DIR = os.path.abspath(os.path.join(__file__, ".."))
CACHE_DIR = os.path.join(ROOT_DIR, "cache")

for dir in [CACHE_DIR]:
    os.makedirs(dir, exist_ok=True)
