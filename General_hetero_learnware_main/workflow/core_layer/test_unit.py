"""
This file contains two parts:
1. learn a feature mapping based on RKME or raw data given the class mapping:
    - train_mapping_test_unit: learn a mapping
2. learn a class transfer matrix based on RKME
    - get_cls_transfer_mat_test_unit: learn a class transfer matrix and get the target class ratio
    - generate_best_class_mapping: generate the best class mapping based on the class transfer matrix and the target class ratio
TODO:
1. source, target (raw data, spec, requirement)
"""

from typing import Optional, Union
from copy import deepcopy
from dataclasses import asdict
from ...benchmarks import (
    LearnwareBenchmark,
)
from .model_reuse_runtime import (
    train_mapping_from_data,
    train_mapping_from_spec,
    get_cls_transfer_mat_from_spec,
    IdentityModel,
)
from ...baselines import train_lgb_model
from ...baselines import evaluate_loss, evaluate_ensemble, evaluate_ensemble_given_class_mapping

import torch
from typing import Dict

from ...utils import fix_seed

from .model_reuse_runtime import SpecInfo, ModelParams, TrainingParams, ValidationParams
from dataclasses import dataclass
import numpy as np
from ...core.specification import LabeledSpecificationCLS

@dataclass
class ExpParas:
    model_paras: ModelParams = ModelParams()
    training_paras: TrainingParams = TrainingParams(cuda_idx=0, verbose=1)
    validation_paras: ValidationParams = ValidationParams()  # add val_model

    def to_dict(self):
        return {
            "model_paras": asdict(self.model_paras),
            "training_paras": asdict(self.training_paras),
            "validation_paras": self.validation_paras.to_dict(),
        }


@dataclass
class PartialSampleDetails:
    """Configuration for partial-sample user-task experiments.

    Parameters
    ----------
    partial_sample : bool, default=False
        Whether to use sampled labeled data instead of the full training set.
    n_sample_target : int, default=100
        Number of labeled target samples when partial sampling is enabled.
    selected_target_idx : int, default=0
        Sampling repeat index (typically in [0, 4]) when partial sampling is enabled.
    target_spec_use_unlabeled_data : bool, default=True
        Whether requirement generation can use unlabeled target-distribution information.

    Returns
    -------
    PartialSampleDetails
        Partial-sample configuration object.
    """

    partial_sample: bool = False
    n_sample_target: int = 100
    selected_target_idx: int = 0
    target_spec_use_unlabeled_data: bool = True


def identical_class_mapping(n_classes: int = 2) -> np.ndarray:
    return np.array(list(range(n_classes)))


def train_mapping_test_unit(
    source_dataset_name,
    target_dataset_name,
    source_dataset_loader_name='tabzilla',
    target_dataset_loader_name='tabzilla',
    training_data_type="spec",  # "sepc" or "data"
    class_mapping_arr=identical_class_mapping(n_classes=2),
    partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    model_params: ModelParams = ModelParams(),
    training_params: TrainingParams = TrainingParams(),
    validation_params: ValidationParams = ValidationParams(),
    initial_model: Optional[torch.nn.Module] = None,
    source_model_training_strategy: str = "original",
    target_model_training_strategy: str = None,
    random_seed=0,
) -> tuple:
    """
    Train a model using specified source and target datasets and evaluate its performance.

    Parameters
    ----------
    training_data_type : str, optional
        Type of training data, either "spec" or "data". Default is "data".

    Returns
    -------
    tuple: (align_model, res_dict, train_log)
        A tuple containing the trained alignment model, evaluation results, and training log.

    Notes
    -----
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
    fix_seed(random_seed)

    if target_model_training_strategy is None:
        target_model_training_strategy = source_model_training_strategy

    # prepare data
    train_data, val_data, test_data, source_model = prepare_input(
        source_dataset_name,
        target_dataset_name,
        source_dataset_loader_name,
        target_dataset_loader_name,
        training_data_type,
        class_mapping_arr,
        partial_sample_details,
        source_model_training_strategy=source_model_training_strategy,
        val_use_rkme=validation_params.use_rkme,
        cuda_idx=training_params.cuda_idx,
    )

    # train model
    if training_data_type == "data":
        align_model, train_log = train_mapping_from_data(
            source_data=train_data["source_data"],
            target_data=train_data["target_data"],
            class_mapping_arr=train_data["class_mapping_arr"],  # TODO: need change
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            initialize_model=initial_model,
        )
    else:
        align_model, train_log = train_mapping_from_spec(
            spec_info=train_data,
            val_data=val_data,
            test_data=test_data,
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            initial_model=initial_model,
        )

    # get user model prediction
    user_model_prediction = get_user_mdoel_prediction(
        target_dataset_name,
        partial_sample_details,
        target_model_training_strategy,
        target_dataset_loader_name,
    )

    # evaluate model
    if validation_params.final_eval:
        res_dict = evaluate_model(   # NOTE: See inline context for this implementation detail.
            align_model,
            test_data,
            source_model,
            (
                train_data.task_type
                if training_data_type == "spec"
                else train_data["task_type"]
            ),
            class_mapping_arr,
            user_model_prediction,
        )
    else:
        res_dict = {
            "performance": {},
        }

    return align_model, res_dict, train_log


def get_cls_transfer_mat_test_unit(
    source_dataset_name,
    target_dataset_name,
    source_dataset_loader_name='tabzilla',
    target_dataset_loader_name='tabzilla',
    partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    model_params: ModelParams = ModelParams(),
    training_params: TrainingParams = TrainingParams(),
    validation_params: ValidationParams = ValidationParams(),
    source_model_training_strategy: str = "original",
    random_seed=0,
):
    fix_seed(random_seed)

    # prepare data
    train_data, val_data, test_data, source_model = prepare_input(
        source_dataset_name,
        target_dataset_name,
        source_dataset_loader_name,
        target_dataset_loader_name,
        training_data_type="spec",
        class_mapping_arr=None,
        source_model_training_strategy=source_model_training_strategy,
        partial_sample_details=partial_sample_details,
        val_use_rkme=validation_params.use_rkme,
        cuda_idx=training_params.cuda_idx,
    )

    # train model
    cls_transfer_mat, tgt_cls_ratio = get_cls_transfer_mat_from_spec(
        spec_info=train_data,
        val_data=val_data,
        test_data=test_data,
        model_params=model_params,
        training_params=training_params,
        validation_params=validation_params,
    )

    return cls_transfer_mat, tgt_cls_ratio


def generate_best_class_mapping(cls_transfer_mat, tgt_cls_ratio):
    cls_indices = np.argsort(tgt_cls_ratio)[::-1]
    cls_mapping = -np.ones(len(cls_indices), dtype=int)
    cls_mapping_indices = []
    for tgt_cls_index in cls_indices:
        best_src_cls_indices = np.argsort(cls_transfer_mat[:, tgt_cls_index])[::-1]
        for best_src_cls_idx in best_src_cls_indices:
            if best_src_cls_idx not in cls_mapping_indices:
                cls_mapping_indices.append(best_src_cls_idx)
                cls_mapping[tgt_cls_index] = best_src_cls_idx
                break
    n_classes_source = cls_transfer_mat.shape[0]
    best_class_mapping = np.zeros(n_classes_source, dtype=int)
    for i in range(n_classes_source):
        for j, class_mapping_idx in enumerate(cls_mapping):
            if class_mapping_idx == i:
                best_class_mapping[i] = j
                break
    return best_class_mapping


def apply_class_mapping_arr(
    class_mapping_arr: np.ndarray, y: Union[list, np.ndarray, torch.Tensor]
) -> np.ndarray:
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()
    if isinstance(y, list):
        y = np.array(y)
    return np.array([class_mapping_arr[int(yi)] for yi in y])


def filter_spec(specification: LabeledSpecificationCLS, class_mapping_arr: np.ndarray) -> LabeledSpecificationCLS:
    y = specification.get_y()
    mask = np.isin(y, class_mapping_arr)
    spec_filtered = deepcopy(specification)
    spec_filtered.z = spec_filtered.z[mask]
    spec_filtered.y = spec_filtered.y[mask]
    spec_filtered.beta = spec_filtered.beta[mask]
    return spec_filtered

def prepare_input(
    source_dataset_name,
    target_dataset_name,
    source_dataset_loader_name,
    target_dataset_loader_name,
    training_data_type,
    class_mapping_arr,
    partial_sample_details: PartialSampleDetails,
    source_model_training_strategy: str = "original",
    val_use_rkme: bool = False,
    cuda_idx=None,
):
    source_benchmark = LearnwareBenchmark(cuda_idx=cuda_idx, dataloader_name=source_dataset_loader_name)
    target_benchmark = LearnwareBenchmark(cuda_idx=cuda_idx, dataloader_name=target_dataset_loader_name)

    source_data = source_benchmark.get_data(source_dataset_name)
    target_data = target_benchmark.get_data(target_dataset_name)

    n_classes = len(np.unique(target_data["y_train"]))
    if class_mapping_arr is None:
        class_mapping_arr = identical_class_mapping(n_classes=n_classes)
        
    if isinstance(class_mapping_arr, dict):
        source_class_mapping_arr = list(class_mapping_arr.keys())
        target_class_mapping_arr = list(class_mapping_arr.values())
        
        # prepare training source data
        if training_data_type == "data":
            source_data_temp = deepcopy(source_data)
            source_data_temp["y_train"] = apply_class_mapping_arr(
                source_class_mapping_arr, source_data_temp["y_train"]
            )
        elif training_data_type == "spec":
            source_spec = source_benchmark.get_specification(
                source_dataset_name, source_model_training_strategy
            )
            source_sepc_temp = filter_spec(source_spec, source_class_mapping_arr)
            mapped_y = apply_class_mapping_arr(target_class_mapping_arr, source_sepc_temp.y)
            source_sepc_temp.y = torch.tensor(mapped_y, device=source_sepc_temp.y.device)

        # prepare training target data
        if training_data_type == "spec":
            if partial_sample_details.partial_sample:
                sampled_specs = target_benchmark.get_sampled_data_requirement(
                    dataset_name=target_dataset_name,
                    n_samples=partial_sample_details.n_sample_target,
                    use_unlabeled_data=partial_sample_details.target_spec_use_unlabeled_data,
                )
                target_spec = sampled_specs[partial_sample_details.selected_target_idx]
            else:
                target_spec = target_benchmark.get_full_data_requirement(
                    dataset_name=target_dataset_name,
                )
                
            if len(set(target_spec.get_y())) > 2:
                target_spec = filter_spec(target_spec, target_class_mapping_arr)
    else:
        # prepare training source data
        if training_data_type == "data":
            source_data_temp = deepcopy(source_data)
            source_data_temp["y_train"] = apply_class_mapping_arr(
                class_mapping_arr, source_data_temp["y_train"]
            )
        elif training_data_type == "spec":
            source_spec = source_benchmark.get_specification(
                source_dataset_name, source_model_training_strategy
            )
            source_sepc_temp = deepcopy(source_spec)
            mapped_y = apply_class_mapping_arr(class_mapping_arr, source_sepc_temp.y)
            source_sepc_temp.y = torch.tensor(mapped_y, device=source_sepc_temp.y.device)

        # prepare training target data
        if training_data_type == "spec":
            if partial_sample_details.partial_sample:
                sampled_specs = target_benchmark.get_sampled_data_requirement(
                    dataset_name=target_dataset_name,
                    n_samples=partial_sample_details.n_sample_target,
                    use_unlabeled_data=partial_sample_details.target_spec_use_unlabeled_data,
                )
                target_spec = sampled_specs[partial_sample_details.selected_target_idx]
            else:
                target_spec = target_benchmark.get_full_data_requirement(
                    dataset_name=target_dataset_name,
                )
                
            if len(set(target_spec.get_y())) > 2:
                target_spec = filter_spec(target_spec, class_mapping_arr)
            
    # pack the training data
    if training_data_type == "data":
        train_data = {
            "source_data": source_data_temp,
            "target_data": target_data,
            "task_type": source_data["task_type"],
            "class_mapping_arr": class_mapping_arr,
        }
    else:
        train_data = SpecInfo(
            source_spec=source_sepc_temp,
            target_spec=target_spec,
            task_type=source_data["task_type"],
            class_mapping_arr=class_mapping_arr,
        )

    # prepare validation data
    if val_use_rkme:
        val_data = {
            "val_X": target_spec.get_z(),
            "val_y": target_spec.get_y(),
            "val_coef": target_spec.get_beta(),
        }
    else:
        if partial_sample_details.partial_sample:
            sampled_target_data = target_benchmark.get_sampled_labeled_data(
                target_dataset_name, n_samples=partial_sample_details.n_sample_target
            )[partial_sample_details.selected_target_idx]
            val_data = {
                "val_X": sampled_target_data["X_train"],
                "val_y": sampled_target_data["y_train"],
            }
        else:
            val_data = {
                "val_X": target_data["X_train"],
                "val_y": target_data["y_train"],
            }

    # prepare test data
    test_data = {
        "test_X": target_data["X_test"],
        "test_y": target_data["y_test"],
    }

    # prepare source model
    source_model = source_benchmark.get_model(
        source_dataset_name, source_model_training_strategy
    )

    return train_data, val_data, test_data, source_model


def get_user_mdoel_prediction(
    target_dataset_name,
    partial_sample_details: PartialSampleDetails,
    target_model_training_strategy: str = "original",
    target_dataset_loader_name: str = "tabzilla",
):
    target_benchmark = LearnwareBenchmark(dataloader_name=target_dataset_loader_name)
    target_data = target_benchmark.get_data(target_dataset_name)
    Xt_test, _ = target_data["X_test"], target_data["y_test"]
    if partial_sample_details.partial_sample:
        model = target_benchmark.get_model_partial_sample(
            target_dataset_name,
            selected_idx=partial_sample_details.selected_target_idx,
            n_samples=partial_sample_details.n_sample_target,
        )
    else:
        model = target_benchmark.get_model(
            target_dataset_name, target_model_training_strategy
        )
    user_model_prediction = model.predict_proba(Xt_test)
    return user_model_prediction


def evaluate_model(
    align_model,
    target_data,
    source_model,
    task_type,
    class_mapping_arr,
    user_model_prediction=None,
) -> dict:
    """
    Evaluate the performance of a source model and optionally an ensemble with a user model.

    Parameters
    ----------
    align_model : object
        The alignment model used to transform predictions.
    target_data : dict
        Dictionary containing test features and labels.
    source_model : object
        The source model to be evaluated.
    task_type : str
        Type of task (e.g., classification, regression).
    class_mapping_arr : np.ndarray
        Class mapping array.
    user_model_prediction : array-like, optional
        Predictions from a user-provided model, if available.

    Returns
    -------
    dict
        A dictionary containing the performance and predictions of the models.

    Notes
    -----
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
    """
    Xt_test, yt_test = target_data["test_X"], target_data["test_y"]
    if np.sum(class_mapping_arr) == 1 and user_model_prediction.shape[1]<=2:
        source_model_prediction = get_source_model_prediction(
            source_model, Xt_test, align_model, task_type, class_mapping_arr
        )
        source_model_performance = evaluate_loss(
            task_type, yt_test, source_model_prediction
        )
        ensemble_performance = None
        if user_model_prediction is not None:
            ensemble_performance = evaluate_ensemble(
                [source_model_prediction, user_model_prediction], yt_test
            )
            user_model_performance = evaluate_loss(
                task_type, yt_test, user_model_prediction
            )
    else:
        print("class_mapping_arr:", class_mapping_arr)
        print("element of yt_test:", np.unique(yt_test))
        source_model_prediction = get_source_model_prediction(
            source_model, Xt_test, align_model, task_type
        )
        print("shape of source_model_prediction:", source_model_prediction.shape)
        source_model_performance = evaluate_loss(
            task_type, yt_test, source_model_prediction, model_classes=class_mapping_arr
        )
        ensemble_performance = None
        if user_model_prediction is not None:
            user_model_performance = evaluate_loss(
                task_type, yt_test, user_model_prediction
            )
            if isinstance(class_mapping_arr, dict):
                source_class_mapping_arr = list(class_mapping_arr.keys())
                target_class_mapping_arr = list(class_mapping_arr.values())
                source_model_prediction = np.array([source_model_prediction[:, i] for i in source_class_mapping_arr]).T
                user_model_prediction = np.array([user_model_prediction[:, i] for i in target_class_mapping_arr]).T
            else:
                user_model_prediction = np.array([user_model_prediction[:, i] for i in class_mapping_arr]).T
            ensemble_performance = evaluate_ensemble_given_class_mapping(
                [source_model_prediction, user_model_prediction], yt_test, class_mapping_arr
            )
    res_dict = {
        "performance": {
            "source_model_performance": source_model_performance,
            "user_model_performance": user_model_performance,
            "ensemble_performance": ensemble_performance,
        },
        "source_model_prediction": source_model_prediction,
        "user_model_prediction": user_model_prediction,
    }
    print(res_dict['performance'])
    return res_dict


def get_source_model_prediction(
    source_model, Xt_test, align_model, task_type, class_mapping_arr=None
):
    parameters = list(align_model.parameters())
    if len(parameters) == 0:
        if task_type == "classification":
            return source_model.predict_proba(Xt_test)
        else:
            return source_model.predict(Xt_test)
    else:
        align_model.eval()

        device = next(align_model.parameters()).device
        dtype = next(align_model.parameters()).dtype
        Xt_test = torch.as_tensor(Xt_test, device=device, dtype=dtype)

        Xt_test_aligned = align_model(Xt_test)
        Xt_test_aligned = Xt_test_aligned.detach().cpu().numpy()

        if task_type == "classification":
            source_model_prediction = source_model.predict_proba(Xt_test_aligned)
            if class_mapping_arr is not None:
                source_model_prediction = source_model_prediction[:, class_mapping_arr]
        else:
            source_model_prediction = source_model.predict(Xt_test_aligned)

    return source_model_prediction
