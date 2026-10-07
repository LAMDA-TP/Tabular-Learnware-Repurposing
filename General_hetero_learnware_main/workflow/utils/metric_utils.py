import os
import pandas as pd
from tqdm import tqdm
from loguru import logger
from copy import deepcopy
import argparse

from ..config import RES_DIR
from .dataset_utils import get_task_list
from ..core_layer.test_unit_extended import (
    class_mapping_test,
    ExpParas,
    PartialSampleDetails,
    ModelParams,
    TrainingParams,
    ValidationParams,
)
from ...benchmarks import LearnwareBenchmark

ROOT_RES_DIR = os.path.join(RES_DIR, "formal_procedure")
FULL_SAMPLE_RES_DIR = os.path.join(ROOT_RES_DIR, "full_sample")
PARTIAL_SAMPLE_RES_DIR = os.path.join(ROOT_RES_DIR, "partial_sample")

DEFULT_EXP_PARAS = ExpParas(
    model_paras=ModelParams(train_model_type="table_linear"),
    training_paras=TrainingParams(manifold_coef=1e-2, verbose=0),
    validation_paras=ValidationParams(validation=False, val_monitor_test=False),
)
""" Default Exp Paras
    model_paras: ModelParams
        - train_model_type: str = "table_linear", Single layer linear model with activation function
        - hidden_dim_strategy: str = "average", The hidden layer size is the average of input and output dimensions
        
    training_paras: TrainingParams
        - manifold_coef: float = 1e-2, Coefficient for manifold regularization
        - verbose: int = 0, The verbosity level during training, minimal output
        
    validation_paras: ValidationParams
        - validation: bool = False, Whether to enable validation during training
        - val_monitor_test: bool = False, Whether to monitor the test during validation
"""


def get_metric_res(
    target_dataset_name,
    source_dataset_names,
    suffix,
    partial_sample_details: PartialSampleDetails,
    regenerate=False,
    cuda_idx=None,
):
    """
    Retrieve or generate the metric results for the given target dataset.

    Parameters
    ----------
    target_dataset_name : str
        The name of the target dataset.

    Returns
    -------
    pd.Series
        A pandas Series containing the metrics for each source dataset, indexed by the source dataset names.
    """
    # Extract the partial sample details
    if partial_sample_details.partial_sample:
        selected_target_idx = partial_sample_details.selected_target_idx
        n_sample_target = partial_sample_details.n_sample_target
        metric_file_path = os.path.join(
            PARTIAL_SAMPLE_RES_DIR,
            f"{target_dataset_name}_{n_sample_target}_{selected_target_idx}_metric_{suffix}.json",
        )
    else:
        metric_file_path = os.path.join(
            FULL_SAMPLE_RES_DIR, f"{target_dataset_name}_metric_{suffix}.json"
        )

    # Check if the metric file already exists
    if os.path.exists(metric_file_path) and not regenerate:
        # Read and return the metric list from the file
        metric_res = pd.read_json(metric_file_path, typ="series")
        logger.info(f"Read metric results from {metric_file_path}")
    else:
        logger.info(f"Generating metric results for {target_dataset_name}")

        # Generate the metric list if the file does not exist
        source_list = []
        metric_res = []

        for source_dataset_name in tqdm(source_dataset_names):
            best_val_loss, _, _ = get_metric(
                target_dataset_name,
                source_dataset_name,
                partial_sample_details,
                cuda_idx=cuda_idx,
            )
            source_list.append(source_dataset_name)
            metric_res.append(best_val_loss)

        # Transform the performance list to a pd.Series
        metric_res = pd.Series(metric_res, index=source_list)

        # Save the metric list to the file
        metric_res.to_json(metric_file_path, indent=4)
        logger.info(f"Saved metric results to {metric_file_path}")

    return metric_res


def get_metric(
    target_dataset_name,
    source_dataset_name,
    partial_sample_details: PartialSampleDetails,
    cuda_idx=None,
):
    exp_paras = deepcopy(DEFULT_EXP_PARAS)

    exp_paras.training_paras.cuda_idx = cuda_idx
    exp_paras.validation_paras.val_model = LearnwareBenchmark().get_model(
        source_dataset_name
    )
    exp_paras.validation_paras.final_eval = False
    exp_paras.validation_paras.use_rkme = True  # metric is calculated on the user RKME

    best_model, res = class_mapping_test(
        source_dataset_name=source_dataset_name,
        target_dataset_name=target_dataset_name,
        partial_sample_details=partial_sample_details,
        exp_paras=exp_paras,
        fig_dir=None,
    )
    best_class_mapping = res["summary"]["best_class_mapping"]
    best_val_loss = res["results"][best_class_mapping]["train_log"]["best_val_perf"]
    return best_val_loss, best_model, best_class_mapping


def parse_args():
    parser = argparse.ArgumentParser(description="Process some datasets.")
    parser.add_argument(
        "-s",
        "--selected_idx",
        type=int,
        default=0,
        help="Index of the selected target dataset",
    )
    return parser.parse_args()


# python -m General_hetero_learnware_main.workflow.utils.metric_utils -s -1
if __name__ == "__main__":
    args = parse_args()
    selected_idx = args.selected_idx

    if selected_idx == -1:
        partial_sample_details = PartialSampleDetails(partial_sample=False)
    else:
        partial_sample_details = PartialSampleDetails(
            partial_sample=True, selected_target_idx=selected_idx
        )

    if selected_idx == -1:
        cuda_idx = 0
    else:
        cuda_idx = selected_idx

    for n_classes in [4, 5, 6]:
        whole_dataset_list = get_task_list(n_classes=n_classes)
        for target_dataset_name in tqdm(whole_dataset_list):

            source_dataset_names = [
                dataset_name
                for dataset_name in whole_dataset_list
                if dataset_name != target_dataset_name
            ]

            os.environ["CUDA_VISIBLE_DEVICES"] = f"{cuda_idx}"
            metric_res = get_metric_res(
                target_dataset_name=target_dataset_name,
                source_dataset_names=source_dataset_names,
                suffix="full",
                partial_sample_details=partial_sample_details,
                cuda_idx=cuda_idx,
                regenerate=True,
            )
