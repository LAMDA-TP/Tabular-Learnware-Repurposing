import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FORMAL_PROCEDURE_DIR = os.path.join(RESULTS_DIR, "formal_procedure")
FULL_SAMPLE_RES_DIR = os.path.join(FORMAL_PROCEDURE_DIR, "full_sample")
PARTIAL_SAMPLE_RES_DIR = os.path.join(FORMAL_PROCEDURE_DIR, "partial_sample")
FEATURE_ALIGNED_MODELS_DIR = os.path.join(
    FORMAL_PROCEDURE_DIR, "feature_aligned_models"
)  # todo: maybe need to change
CLASS_MAPPING_LIST_DIR = os.path.join(
    FORMAL_PROCEDURE_DIR, "class_mapping_list"
)  # todo: maybe need to change
FEATURE_ALIGNED_MODELS_NO_VALIDATION_DIR = os.path.join(
    FORMAL_PROCEDURE_DIR, "feature_aligned_models_no_validation"
)  # todo: maybe need to change
CLASS_MAPPING_LIST_NO_VALIDATION_DIR = os.path.join(
    FORMAL_PROCEDURE_DIR, "class_mapping_list_no_validation"
)  # todo: maybe need to change

MAPPING_CACHE_DIR = os.path.join(RESULTS_DIR, "mapping_cache")

SUMMARY_RES_DIR = os.path.join(RESULTS_DIR, "summary")

HEURISTIC_TEST_DIR = os.path.join(RESULTS_DIR, "heuristic_test")

CORE_EXPERIMENT_RES_DIR = os.path.join(RESULTS_DIR, "core_experiments")

# Backward-compatible aliases.
RES_DIR = RESULTS_DIR
MAPPING_INFO_CACHE_DIR = MAPPING_CACHE_DIR
NEW_WORKFLOW_RES_DIR = CORE_EXPERIMENT_RES_DIR

for dir in [
    RESULTS_DIR,
    MAPPING_CACHE_DIR,
    CORE_EXPERIMENT_RES_DIR,
]:
    if not os.path.exists(dir):
        os.makedirs(dir)
