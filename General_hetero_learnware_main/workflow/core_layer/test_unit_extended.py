"""
The major functions are:
- class_mapping_test_unit: traverse all the class mapping arrays and train the mapping for each class mapping array, select the best one based on the validation performance
- class_mapping_test: get the mapping function and the best class mapping array, plot the performance curve

Note:
- This is a relization of brute force search of the best class mapping array, which is time-consuming.
"""

from .test_unit import (
    train_mapping_test_unit,
    PartialSampleDetails,
    ModelParams,
    TrainingParams,
    ValidationParams,
    ExpParas,
)
from ...benchmarks import LearnwareBenchmark
import matplotlib.pyplot as plt
import numpy as np
import os
from copy import deepcopy
from loguru import logger
import pandas as pd
from dataclasses import dataclass, asdict, field
import json
import itertools
from typing import List, Optional
import math


def class_mapping_test(
    source_dataset_name,
    target_dataset_name,
    source_dataset_loader_name='tabzilla',
    target_dataset_loader_name='tabzilla',
    partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    exp_paras: ExpParas = ExpParas(),
    fig_dir=None,
    random_seed=0,
    source_model_training_strategy: str = "original",
    target_model_training_strategy: str = None,
):
    """
    Conduct a flip test to train and evaluate models with and without flipping the target data.

    Returns
    -------
    tuple (best_model, res)
        A tuple containing the best alignment model and a results dictionary.

    Notes
    -----
    The results dictionary (res) contains the following keys:
    - 'source' : str
        The name of the source dataset.
    - 'target' : str
        The name of the target dataset.
    - 'exp_paras' : dict
        Dictionary containing the experimental parameters:
        - 'partial_sample_details' : PartialSampleDetails
            Details of partial samples used for training.
        - 'model_params' : ModelParams
            Parameters for model initialization.
        - 'training_params' : TrainingParams
            Parameters for training configuration.
        - 'validation_params' : ValidationParams
            Parameters for validation configuration.
    - 'results' : dict
        Dictionary with results for each flip value:
        - flip (bool) : dict
            Dictionary with the results for the corresponding flip value:
            - 'res_dict' : dict
                The evaluation results dictionary from `evaluate_model`.
            - 'train_log' : dict
                The training log from `train_mapping_test_unit`.
    - 'summary' : dict
        Summary of the results analysis, including the best flip value.
        - 'best_flip' : bool
                The flip value (True or False) that resulted in the best performance.
        - 'best_performance' : float
            The best performance metric achieved.
        - 'indicator' : bool
            Indicator of whether better validation performance correlates with better source model performance.

    The returned dictionary (res_dict) contains the following keys:
    - 'performance' : dict
        Dictionary with the performance metrics:
        - 'source_model_performance' : float
            Performance of the source model on the test data.
        - 'user_model_performance' : float, optional
            Performance of the user model on the test data, if provided.
        - 'ensemble_performance' : float, optional
            Performance of the ensemble of source and user models on the test data, if user model predictions are provided.
    - 'source_model_prediction' : array-like
        Predictions made by the source model on the test data.
    - 'user_model_prediction' : array-like, optional
        Predictions made by the user model on the test data, if provided.

    The training log (train_log) is a dictionary with the following keys:
    - 'train_loss' : list of float
        The training loss for each epoch.
    - 'val_perf' : list of float
        The validation performance for each epoch.
    - 'smooth_val_perf' : list of float
        The smoothed validation performance for each epoch.
    - 'test_perf' : list of float
        The test performance for each epoch.
    - 'best_val_perf' : float
        The best smoothed validation performance observed during training.
    """
    # Run the class mapping test unit
    best_model, res = class_mapping_test_unit(
        source_dataset_name=source_dataset_name,
        target_dataset_name=target_dataset_name,
        source_dataset_loader_name=source_dataset_loader_name,
        target_dataset_loader_name=target_dataset_loader_name,
        partial_sample_details=partial_sample_details,
        model_params=exp_paras.model_paras,
        training_params=exp_paras.training_paras,
        validation_params=exp_paras.validation_paras,
        random_seed=random_seed,
        source_model_training_strategy=source_model_training_strategy,
        target_model_training_strategy=target_model_training_strategy,
    )

    # Visualize the results
    # TODO: restrict the n_classes
    if fig_dir is not None and exp_paras.validation_paras.validation:
        plot_flip_res(res, res_dir=fig_dir)

    return best_model, res


def class_mapping_test_unit(
    source_dataset_name,
    target_dataset_name,
    partial_sample_details: PartialSampleDetails,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
    source_dataset_loader_name='tabzilla',
    target_dataset_loader_name='tabzilla',
    random_seed=0,
    source_model_training_strategy: str = "original",
    target_model_training_strategy: str = None,
):
    """
    Train and evaluate models with and without flipping the target data, comparing their performances.

    Returns
    -------
    tuple
        A tuple containing the best alignment model and a results dictionary.

    Notes
    -----
    The results dictionary (res) contains the following keys:
    - 'source' : str
        The name of the source dataset.
    - 'target' : str
        The name of the target dataset.
    - 'exp_paras' : dict
        Dictionary containing the experimental parameters:
        - 'partial_sample_details' : PartialSampleDetails
            Details of partial samples used for training.
        - 'model_params' : ModelParams
            Parameters for model initialization.
        - 'training_params' : TrainingParams
            Parameters for training configuration.
        - 'validation_params' : ValidationParams
            Parameters for validation configuration.
    - 'results' : dict
        Dictionary with results for each flip value:
        - flip (bool) : dict
            Dictionary with the results for the corresponding flip value:
            - 'res_dict' : dict
                The evaluation results dictionary from `evaluate_model`.
            - 'train_log' : dict
                The training log from `train_mapping_test_unit`.
    - 'summary' : dict
        Summary of the results analysis, including the best flip value.
        - 'best_flip' : bool
            The flip value (True or False) that resulted in the best performance.
        - 'best_performance' : float
            The best performance metric achieved.
        - 'indicator' : bool
            Indicator of whether better validation performance correlates with better source model performance.

    The returned dictionary (res_dict) contains the following keys:
    - 'performance' : dict
        Dictionary with the performance metrics:
        - 'source_model_performance' : float
            Performance of the source model on the test data.
        - 'user_model_performance' : float, optional
            Performance of the user model on the test data, if provided.
        - 'ensemble_performance' : float, optional
            Performance of the ensemble of source and user models on the test data, if user model predictions are provided.
    - 'source_model_prediction' : array-like
        Predictions made by the source model on the test data.
    - 'user_model_prediction' : array-like, optional
        Predictions made by the user model on the test data, if provided.

    The training log (train_log) is a dictionary with the following keys:
    - 'train_loss' : list of float
        The training loss for each epoch.
    - 'val_perf' : list of float
        The validation performance for each epoch.
    - 'smooth_val_perf' : list of float
        The smoothed validation performance for each epoch.
    - 'test_perf' : list of float
        The test performance for each epoch.
    - 'best_val_perf' : float
        The best smoothed validation performance observed during training.
    """
    # Initialize the results dictionary
    res = {
        "source": source_dataset_name,
        "target": target_dataset_name,
        "exp_paras": {
            "partial_sample_details": partial_sample_details,
            "model_params": model_params,
            "training_params": training_params,
            "validation_params": validation_params,
        },
        "results": {},
    }
    align_models = {}

    all_class_mapping = generate_all_class_mapping(
        target_dataset_name, source_dataset_name
    )

    # Iterate over the flip values
    for class_mapping_arr in all_class_mapping:
        align_model, res_dict, train_log = train_mapping_test_unit(
            source_dataset_name=source_dataset_name,
            target_dataset_name=target_dataset_name,
            source_dataset_loader_name=source_dataset_loader_name,
            target_dataset_loader_name=target_dataset_loader_name,
            training_data_type="spec",
            class_mapping_arr=class_mapping_arr,
            partial_sample_details=partial_sample_details,
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            random_seed=random_seed,
            source_model_training_strategy=source_model_training_strategy,
            target_model_training_strategy=target_model_training_strategy,
        )

        print(
            f"class_mapping_arr: {class_mapping_arr}, Performance: {res_dict['performance']}"
        )
        key = tuple(class_mapping_arr.tolist())
        res["results"][key] = {
            "res_dict": res_dict,
            "train_log": train_log,
        }
        align_models[key] = align_model

    # res analysis
    res = add_res_analysis(res, all_class_mapping)
    best_model = align_models[res["summary"]["best_class_mapping"]]

    # print res
    print_class_mapping_test_results(res, all_class_mapping)

    return best_model, res


def generate_all_class_mapping(target_dataset_name, source_dataset_name):
    benchmark = LearnwareBenchmark()
    n_classes_target = benchmark.get_n_classes(target_dataset_name)
    n_classes_source = benchmark.get_n_classes(source_dataset_name)
    if n_classes_target != n_classes_source:
        raise ValueError(
            "The number of classes in the source and target datasets must be the same."
        )

    if n_classes_target == 1:
        permutations = itertools.permutations(range(2))
    else:
        permutations = itertools.permutations(range(n_classes_target))
    all_class_mapping = [np.array(p) for p in permutations]
    return all_class_mapping


def add_res_analysis(res, all_class_mapping: List[np.ndarray]):
    """
    Analyze the results of the flip test and add a summary to the results dictionary.

    Parameters
    ----------
    res : dict
        The results dictionary from the flip test, containing performance metrics and training logs for each flip value.

    Returns
    -------
    dict
        The updated results dictionary with added analysis and summary.

    Notes
    -----
    The updated results dictionary (res_analysis) contains:
    - 'summary' : dict
        Summary of the analysis with the following keys:
        - 'best_flip' : bool
            The flip value (True or False) that resulted in the best performance.
        - 'best_performance' : float
            The best performance metric achieved.
        - 'indicator' : bool
            Indicator of whether better validation performance correlates with better source model performance.
    """
    res_analysis = deepcopy(res)
    res_analysis["summary"] = {}

    # add best performance
    best_class_mapping, best_performance = get_best_class_mapping(
        res, all_class_mapping
    )
    res_analysis["summary"]["best_class_mapping"] = best_class_mapping
    res_analysis["summary"]["best_performance"] = best_performance

    return res_analysis


def get_best_class_mapping(res, all_class_mapping: List[np.ndarray]):
    # Initialize the best class mapping
    best_class_mapping = None
    best_val_performance = float("-inf")

    # Iterate over the class mapping arrs
    for class_mapping_arr in all_class_mapping:
        key = tuple(class_mapping_arr.tolist())
        performance = res["results"][key]["train_log"]["best_val_perf"]
        if performance > best_val_performance:
            best_val_performance = performance
            best_class_mapping = key

    best_performance = res["results"][best_class_mapping]["res_dict"]

    return best_class_mapping, best_performance


def print_class_mapping_test_results(res, all_class_mapping: List[np.ndarray]):
    print(f"Aggregated results for {res['source']} -> {res['target']}")
    print(f"Experiment details: {res['exp_paras']}")
    for class_mapping_arr in all_class_mapping:
        key = tuple(class_mapping_arr.tolist())
        print(
            f"Class mapping arr: {class_mapping_arr}, Performance: {res['results'][key]['res_dict']['performance']}, Val perf: {res['results'][key]['train_log']['best_val_perf']}"
        )
    best_class_mapping, best_performance = (
        res["summary"]["best_class_mapping"],
        res["summary"]["best_performance"],
    )
    print(
        f"Best best_class_mapping: {best_class_mapping}, Best performance: {best_performance['performance']}"
    )


def find_closest_factors(n):
    sqrt_n = int(math.sqrt(n))

    for i in range(sqrt_n, 0, -1):
        if n % i == 0:
            factor1 = i
            factor2 = n // i
            return factor1, factor2


def plot_flip_res(
    res,
    res_dir,
):
    source_dataset_name = res["source"]
    target_dataset_name = res["target"]

    n_figs = len(res["results"])
    all_class_mapping = res["results"].keys()
    n_rows, n_cols = find_closest_factors(n_figs)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 6 * n_rows))

    training_data_type = "spec"
    partial_sample = res["exp_paras"]["partial_sample_details"].partial_sample
    if partial_sample:
        selected_target_idx = res["exp_paras"][
            "partial_sample_details"
        ].selected_target_idx

    # Initialize min and max values
    min_y1 = float("inf")
    max_y1 = float("-inf")
    min_y2 = float("inf")
    max_y2 = float("-inf")

    # First pass to determine the ranges
    for class_mapping_arr in all_class_mapping:
        performance_list = res["results"][class_mapping_arr]["train_log"]
        has_test_perf = "test_perf" in performance_list
        performance_list = pd.DataFrame(performance_list).to_numpy()

        min_y1 = min(min_y1, performance_list[:, 0].min())
        max_y1 = max(max_y1, performance_list[:, 0].max())
        min_y2 = min(min_y2, performance_list[:, 1:].min())
        max_y2 = max(max_y2, performance_list[:, 1:].max())

    # Second pass to plot with consistent ranges
    for i, class_mapping_arr in enumerate(all_class_mapping):

        performance_list = res["results"][class_mapping_arr]["train_log"]
        performance_list = pd.DataFrame(performance_list).to_numpy()
        x_list = range(performance_list.shape[0])

        # Specify the current axis
        ax1 = axes[i]

        # Plotting on the first y-axis
        ax1.plot(
            x_list,
            performance_list[:, 0],
            label="Total Loss",
            color="tab:blue",
        )
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper left")
        ax1.tick_params(axis="y")

        # Set the same x and y limits
        ax1.set_ylim(min_y1, max_y1)

        # Creating a second y-axis
        ax2 = ax1.twinx()
        ax2.plot(
            x_list,
            performance_list[:, 1],
            label="Validation Loss",
            color="tab:red",
        )
        ax2.plot(
            x_list,
            performance_list[:, 2],
            label="Smoothed Val Loss",
            color="tab:green",
        )
        if has_test_perf:
            ax2.plot(
                x_list,
                performance_list[:, 3],
                label="Test Loss",
                color="tab:purple",
            )
        ax2.set_ylabel("Performance Metrics")
        ax2.legend(loc="upper right")
        ax2.tick_params(axis="y")

        # Set the same y limits for the second y-axis
        ax2.set_ylim(min_y2, max_y2)

        ax1.set_title(
            f"{source_dataset_name} -> {target_dataset_name} (class_mapping_arr: {class_mapping_arr})"
        )

    temp_dir = os.path.join(res_dir, target_dataset_name)
    os.makedirs(temp_dir, exist_ok=True)

    plt.tight_layout()
    if partial_sample:
        save_path = os.path.join(
            temp_dir,
            f"{source_dataset_name}-({training_data_type})-({selected_target_idx}).png",
        )
    else:
        save_path = os.path.join(
            temp_dir, f"{source_dataset_name}-({training_data_type}).png"
        )
    plt.savefig(save_path, dpi=300)
    logger.info(f"Save performance-loss curve to {save_path}")

