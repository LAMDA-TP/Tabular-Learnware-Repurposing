import torch
from torch import nn
from copy import deepcopy
import numpy as np

from typing import Optional, Any
from ....benchmarks import LearnwareBenchmark
from ....utils import fix_seed

from .train import (
    DataParams,
    ModelParams,
    TrainingParams,
    ValidationParams,
    initialize_device,
    MMDDistance,
    initialize_model,
    optim,
    Optimizer,
    SpecInfo,
)


def train_mapping_rkme(
    data_params: DataParams,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
    initial_model: Optional[nn.Module] = None,
) -> tuple:
    # Initialize the device
    device, cuda_idx = initialize_device(cuda_idx=training_params.cuda_idx)

    # Initialize the loss
    mmd_calculator = MMDDistance(
        task_type=data_params.train_data["task_type"],
        gamma=1e-1,
        cond_mmd_coef=0,
        cuda_idx=cuda_idx,
    )

    # Initialize the model
    if initial_model is None:
        model = initialize_model(model_params, data_params, device)
    else:
        model = deepcopy(initial_model).to(device)
    model.train()

    # Initialize the optimizer
    optimizer = optim.Adam(model.parameters(), lr=training_params.lr)

    # Train the model
    for epoch in range(training_params.epochs):
        train_loss = train_epoch(
            model=model,
            optimizer=optimizer,
            mmd_calculator=mmd_calculator,
            data_params=data_params,
            manifold_coef=training_params.manifold_coef,
        )

    model.eval()
    return model


def train_epoch(
    model: Any,
    optimizer: Optimizer,
    mmd_calculator: MMDDistance,
    data_params: DataParams,
    manifold_coef: float = 0,
):
    optimizer.zero_grad()
    Xt_train = data_params.train_data["Xt_train"]
    Xt_aligned = model(Xt_train)
    loss = mmd_calculator._compute_mmd(
        user_X=Xt_aligned,
        user_weight=data_params.train_data["Xt_weight"],
        target_X=data_params.train_data["Xs_train"],
        target_weight=data_params.train_data["Xs_weight"],
    )

    loss.backward()
    optimizer.step()
    return loss.item()


def train_mapping_rkme_from_spec(
    spec_info: SpecInfo,
    val_data: dict,
    test_data: dict,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
    initial_model: Optional[nn.Module] = None,
) -> tuple:
    """
    Returns
    -------
    tuple
        A tuple containing the trained model and a training log.

    Notes
    -----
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
    # Initialize the device
    device, cuda_idx = initialize_device(cuda_idx=training_params.cuda_idx)
    training_params.cuda_idx = cuda_idx

    # Transform the specification information to input data
    data_params = transform_spec_to_input(spec_info, val_data, test_data, device)

    # Train the model
    model = train_mapping_rkme(
        data_params=data_params,
        model_params=model_params,
        training_params=training_params,
        validation_params=validation_params,
        initial_model=initial_model,
    )
    return model


def transform_spec_to_input(
    spec_info: SpecInfo, val_data: dict, test_data: dict, device
) -> DataParams:
    source_spec, target_spec, task_type, class_mapping_arr = (
        spec_info.source_spec,
        spec_info.target_spec,
        spec_info.task_type,
        spec_info.class_mapping_arr,
    )
    Xs_train = source_spec.get_z()
    Xs_weight = source_spec.get_beta()  # todo: normalization?
    Xt_train = target_spec.get_z()
    Xt_weight = target_spec.get_beta()

    Xs_train, Xt_train = (
        torch.Tensor(Xs_train).to(device),
        torch.Tensor(Xt_train).to(device),
    )
    Xs_weight, Xt_weight = (
        torch.Tensor(Xs_weight).to(device).reshape(1, -1),
        torch.Tensor(Xt_weight).to(device).reshape(1, -1),
    )

    data = {
        "Xs_train": Xs_train,
        "Xs_weight": Xs_weight,
        "Xt_train": Xt_train,
        "Xt_weight": Xt_weight,
        "task_type": task_type,
    }

    data_params = DataParams(
        train_data=data,
        val_data=val_data,
        test_data=test_data,
        class_mapping_arr=class_mapping_arr,
    )
    return data_params


def train_mapping_rkme_test_unit(
    source_dataset_name,
    target_dataset_name,
    class_mapping_arr,
    model_params: ModelParams = ModelParams(),
    training_params: TrainingParams = TrainingParams(),
    validation_params: ValidationParams = ValidationParams(),
    random_seed = 0,
    partial_sample = False,
) -> tuple:

    fix_seed(random_seed)

    # prepare data
    train_data, val_data, test_data, source_model = prepare_input(
        source_dataset_name,
        target_dataset_name,
        class_mapping_arr=class_mapping_arr,
        partial_sample=partial_sample,
        random_seed=random_seed,
    )

    align_model = train_mapping_rkme_from_spec(
        spec_info=train_data,
        val_data=val_data,
        test_data=test_data,
        model_params=model_params,
        training_params=training_params,
        validation_params=validation_params,
    )

    return align_model


def prepare_input(
    source_dataset_name,
    target_dataset_name,
    class_mapping_arr,
    partial_sample,
    random_seed,
):
    benchmark_tabzilla = LearnwareBenchmark(dataloader_name="tabzilla")
    benchmark_talent = LearnwareBenchmark(dataloader_name="talent")

    source_data = benchmark_tabzilla.get_data(source_dataset_name)

    # prepare training source data
    source_spec = benchmark_tabzilla.get_RKME_specification(source_dataset_name)

    # prepare training target data
    # target_spec = benchmark_tabzilla.get_RKME_specification(target_dataset_name)
    if target_dataset_name.startswith("openml"): #TODO
        if partial_sample:
            target_spec = benchmark_tabzilla.get_RKME_requirement_partial_data(target_dataset_name)[random_seed]
        else:
            target_spec = benchmark_tabzilla.get_RKME_requirement_full_data(target_dataset_name)
    else:
        if partial_sample:
            target_spec = benchmark_talent.get_RKME_requirement_partial_data(target_dataset_name)[random_seed]
        else:
            target_spec = benchmark_talent.get_RKME_requirement_full_data(target_dataset_name)

    # pack the training data
    train_data = SpecInfo(
        source_spec=source_spec,
        target_spec=target_spec,
        task_type=source_data["task_type"],
        class_mapping_arr=class_mapping_arr,
    )

    # prepare validation data
    val_data = None

    # prepare test data
    test_data = None

    # prepare source model
    source_model = benchmark_tabzilla.get_model(source_dataset_name)

    return train_data, val_data, test_data, source_model
