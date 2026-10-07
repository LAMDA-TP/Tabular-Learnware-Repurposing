import numpy as np
from torch import optim
import torch
from copy import deepcopy
from typing import Optional, Dict, Any, List, Tuple
from torch import nn
from joblib import Parallel, delayed
from itertools import product

from .loss import MMDDistance, calculate_laplacian_regularizer
from .model import (
    TableResNet,
    TableLinear,
    TableLinearWithActivation,
    TwoLayerTableLinearWithActivation,
)
from learnware.utils import allocate_cuda_idx, choose_device
from ....benchmarks import sample_labeled_data
from ....core.specification import LabeledSpecificationCLS
from ....baselines import evaluate_loss
from dataclasses import dataclass, asdict
from torch.optim import Optimizer
from loguru import logger
import time

#############
# DATACLASS #
#############


@dataclass
class DataParams:
    """
    A class to hold parameters related to training and validation data.

    Parameters
    ----------
    train_data : dict
        A dictionary containing the training data. The dictionary must
        contain the following keys:
        - 'src_X': Training features for the source domain.
        - 'src_W': Weights for the source domain training features.
        - 'src_y': Labels for the source domain training data.
        - 'tgt_X': Training features for the target domain.
        - 'tgt_W': Weights for the target domain training features.
        - 'tgt_y': Labels for the target domain training data.
        - 'task_type': The type of task (e.g., classification, regression).
    val_data : dict, optional
        A dictionary containing the validation data. The dictionary must
        contain the following keys:
        - 'val_X': Validation features.
        - 'val_y': Labels for the validation data.
        Default is None.
    test_data : dict, optional
        A dictionary containing the test data. The dictionary must
        contain the following keys:
        - 'test_X': Test features.
        - 'test_y': Labels for the test data.
        Default is None.
    class_mapping_arr : np.ndarray, optional
        An array containing the class mapping for the target domain.

    Attributes
    ----------
    train_data : dict
        A dictionary containing the training data with the specified keys.
    val_data : dict or None
        A dictionary containing the validation data with the specified keys,
        or None if not provided.
    test_data : dict or None
        A dictionary containing the test data with the specified keys,
        or None if not provided.
    class_mapping_arr : np.ndarray or None
        An array containing the class mapping for the target domain,
        or None if not provided.
    """

    train_data: Dict
    val_data: Optional[Dict] = None
    test_data: Optional[Dict] = None
    class_mapping_arr: np.ndarray = None


@dataclass
class ModelParams:
    """
    ModelParams is a data class that stores parameters for model training.

    Attributes:
        train_model_type (str): The type of model to train. Default is "linear".
            Options include:
            - "linear": Linear regression or classification model.
            - "table_linear": Single layer linear model with activation function.
            - "two_layer_table_linear": Two layer linear model with activation function.

        hidden_dim_strategy (str): The strategy for determining the hidden layer dimension in neural networks. Default is "average".
            Options include:
            - "average": The hidden layer size is the average of input and output dimensions.
            - "double_input": The hidden layer size is double the input dimension.
            - "sqrt": The hidden layer size is the square root of the input dimension times the output dimension.
    """

    train_model_type: str = "linear"
    hidden_dim_strategy: str = "average"

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainingParams:
    """
    A class to store training parameters for a machine learning model.

    Parameters & Attributes
    ----------
    epochs : int, optional
        The number of training epochs. Default is 200.
    lr : float, optional
        The learning rate for optimization. Default is 1e-1.
    cond_mmd_coef : float, optional
        Coefficient for conditional Maximum Mean Discrepancy (MMD). Default is 10.
    manifold_coef : float, optional
        Coefficient for manifold regularization. Default is 0.
    cuda_idx : int or None, optional
        The index of the CUDA device to use for training. Default is None, which means CPU will be used.
    verbose : int, optional
        The verbosity level during training. Default is 1 (low verbosity).
    """

    epochs: int = 200
    lr: float = 1e-1
    cond_mmd_coef: float = 10
    manifold_coef: float = 0
    cuda_idx: Optional[int] = None
    verbose: int = 1

    def to_dict(self):
        data = asdict(self)
        data.pop("cuda_idx", None)  # NOTE: See inline context for this implementation detail.
        return data


@dataclass
class ValidationParams:
    """
    A class to store validation-related parameters for model evaluation during training.

    Parameters & Attributes
    ----------
    validation : bool, optional
        Whether to enable validation during training. Default is True.
    use_rkme : bool, optional
        Whether to use RKME (Ranked Kernel Mean Embedding) method for validation. Default is False.
    val_monitor_test : bool, optional
        Whether to monitor the test during validation. Default is True.
    final_eval : bool, optional
        Whether to perform final evaluation after training. Default is True.
    start_val_epoch : int, optional
        The epoch at which validation should start. Default is 50.
    min_val_epoch : int, optional
        The minimum number of epochs before validation can occur. Default is 100.
    patient : int, optional
        The patience for early stopping based on validation performance. Default is 30.
    smoothed_coef : float, optional
        Smoothing coefficient for validation metrics. Default is 0.8. Needs hyperparameter tuning.
    val_model : Any, optional
        The model used for validation. Default is None.

    Methods
    -------
    to_dict()
        Converts the validation parameters to a dictionary, excluding 'val_model'.
    """

    validation: Optional[bool] = True
    use_rkme: Optional[bool] = False
    val_monitor_test: Optional[bool] = True
    final_eval: Optional[bool] = True
    start_val_epoch: int = 50
    min_val_epoch: int = 100
    patient: int = 30
    smoothed_coef: float = 0.8  # TODO: need hyperparameter tuning
    val_model: Optional[Any] = None

    def to_dict(self):
        data = asdict(self)
        data.pop("val_model", None)  # Remove 'val_model' key from the dictionary
        return data


@dataclass
class SpecInfo:
    """
    A class to store information about the source and target specifications,
    task type, and class mappings for a machine learning task.

    Parameters & Attributes
    ----------
    source_spec : LabeledSpecificationCLS
        The labeled specification for the source data.
    target_spec : LabeledSpecificationCLS
        The labeled specification for the target data.
    task_type : str
        The type of task (e.g., 'classification', 'regression').
    class_mapping_arr : np.ndarray
        A numpy array containing the class mappings between source and target specifications.
    """

    source_spec: LabeledSpecificationCLS
    target_spec: LabeledSpecificationCLS
    task_type: str
    class_mapping_arr: np.ndarray


##########################
# CORE TRAINING FUNCTION #
##########################


def train_mapping(
    data_params: DataParams,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
    initial_model: Optional[nn.Module] = None,
) -> tuple:
    """
    Train a model with given data, model, training, and validation parameters.

    Parameters
    ----------
    data_params : DataParams
        Parameters and data required for training, validation, and testing.
    model_params : ModelParams
        Parameters and configurations for initializing the model.
    training_params : TrainingParams
        Parameters governing the training process, such as learning rate, epochs, etc.
    validation_params : ValidationParams
        Parameters for validation, including validation model, patience, etc.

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

    # Initialize the loss
    mmd_calculator = MMDDistance(
        task_type=data_params.train_data["task_type"],
        gamma=1e-1,
        cond_mmd_coef=training_params.cond_mmd_coef,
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

    # Initialize the validation
    validation = validation_params.validation
    if validation:
        if not validation_params.use_rkme:
            X_val, y_val = data_params.val_data["val_X"], data_params.val_data["val_y"]
            weight_val = None
        else:
            X_val, y_val = data_params.val_data["val_X"], data_params.val_data["val_y"]
            weight_val = data_params.val_data["val_coef"]
        X_val_tensor = torch.Tensor(X_val).to(device)
        best_val_perf = -float("inf")
        best_state = model.state_dict()
        patience_counter = 0
    smoothed_val_perf = None

    # Initialize the test
    test = True if validation_params.val_monitor_test else False
    if test:
        X_test, y_test = (
            data_params.test_data["test_X"],
            data_params.test_data["test_y"],
        )
        X_test_tensor = torch.Tensor(X_test).to(device)

    # Initialize the training log
    if test:
        train_log = {
            "train_loss": [],
            "val_perf": [],
            "smooth_val_perf": [],
            "test_perf": [],
        }
    else:
        train_log = {
            "train_loss": [],
            "val_perf": [],
            "smooth_val_perf": [],
        }

    # Train the model
    for epoch in range(training_params.epochs):
        train_loss = train_epoch(
            model=model,
            optimizer=optimizer,
            mmd_calculator=mmd_calculator,
            data_params=data_params,
            manifold_coef=training_params.manifold_coef,
        )
        train_log["train_loss"].append(train_loss)
        if test:
            test_perf = val_epoch(
                model=model,
                X_val_tensor=X_test_tensor,
                y_val=y_test,
                source_model=validation_params.val_model,
                class_mapping_arr=data_params.class_mapping_arr,
                task_type=data_params.train_data["task_type"],
            )
            train_log["test_perf"].append(test_perf)
        if validation:
            val_perf = val_epoch(
                model=model,
                X_val_tensor=X_val_tensor,
                y_val=y_val,
                source_model=validation_params.val_model,
                class_mapping_arr=data_params.class_mapping_arr,
                task_type=data_params.train_data["task_type"],
                weight=weight_val,
            )
            train_log["val_perf"].append(val_perf)

            if smoothed_val_perf is None:
                smoothed_val_perf = val_perf
            else:
                smoothed_val_perf = (
                    validation_params.smoothed_coef * smoothed_val_perf
                    + (1 - validation_params.smoothed_coef) * val_perf
                )
            train_log["smooth_val_perf"].append(smoothed_val_perf)

            if epoch >= validation_params.start_val_epoch:
                if smoothed_val_perf > best_val_perf:
                    best_val_perf = smoothed_val_perf
                    best_state = deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if (
                    patience_counter > validation_params.patient
                    and epoch > validation_params.min_val_epoch  # TODO: check the logic
                ):
                    break
        if training_params.verbose:
            print_epoch_res(
                epoch=epoch,
                train_loss=train_loss,
                val_perf=val_perf if validation else None,
                smoothed_val_perf=smoothed_val_perf if smoothed_val_perf else None,
                test_perf=test_perf if test else None,
                patience_counter=patience_counter if validation else None,
            )

    if validation:
        model.load_state_dict(best_state)

    model.eval()
    if not validation:
        if not validation_params.use_rkme:
            X_val, y_val = data_params.val_data["val_X"], data_params.val_data["val_y"]
            weight_val = None
        else:
            X_val, y_val = data_params.val_data["val_X"], data_params.val_data["val_y"]
            weight_val = data_params.val_data["val_coef"]

        X_val_tensor = torch.Tensor(X_val).to(device)
        best_val_perf = val_epoch(
            model=model,
            X_val_tensor=X_val_tensor,
            y_val=y_val,
            source_model=validation_params.val_model,
            class_mapping_arr=data_params.class_mapping_arr,
            task_type=data_params.train_data["task_type"],
            weight=weight_val,
        )
    train_log["best_val_perf"] = best_val_perf

    return model, train_log


def train_mapping_single_cls(
    data_params: DataParams,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,  # only use the val_model
    expected_label: int,  # expected single label for validation model (learnware model) output
):
    """
    Train a model used for feature mapping on the provided training data and evaluate its performance.

    This function trains a feature mapping on the learnware specification (source domain) and user
    requirement (target domain), each containing a single class. The model is trained using the
    MMD distance. After training, the feature transformation model's performance is evaluated on
    the accuracy of the expected label output by the validation model (learnware model) calculated on
    the mapped user requirement.

    Parameters
    ----------
    data_params : DataParams
        Parameters related to the dataset, including training data and task type.
    model_params : ModelParams
        Parameters related to the model architecture and configuration.
    training_params : TrainingParams
        Parameters controlling the training process, such as learning rate, number of epochs,
        and manifold regularization coefficient.
    validation_params : ValidationParams
        Parameters for the validation phase, including the model used for validation.
    expected_label : int
        The expected label for the output of the validation model (used in performance evaluation).

    Returns
    -------
    model : torch.nn.Module
        The trained model after completing the training process.
    train_log : dict
        A dictionary containing the training loss history, with the key 'train_loss' storing a list
        of losses at each epoch.
    final_perf : float
        The final performance of the model on the training data, evaluated using the validation model.

    The final output includes the trained model, the training loss log, and the final performance
    score on the user requirement using the validation model.

    """

    # import time
    # from thop import profile

    # start_time_total = time.time()
    
    # Initialize the device
    device, cuda_idx = initialize_device(cuda_idx=training_params.cuda_idx)

    # data_size_bytes = 0
    
    # num_xt_train = 0
    # num_yt_train = 0
    # num_xt_weight = 0
    # num_xs_train = 0
    # num_ys_train = 0
    # num_xs_weight = 0
    
    # for key in ["Xt_train", "Xt_weight", "Xs_train", "yt_train", "ys_train", "Xs_weight"]:
    #     if key in data_params.train_data:
    #         array = data_params.train_data[key]
            
    #         if isinstance(array, torch.Tensor):
    #             # PyTorch Tensor: numel() * element_size()
    #             data_size_bytes += array.numel() * array.element_size()
    #         elif hasattr(array, 'size') and hasattr(array, 'itemsize'):
    #             data_size_bytes += array.size * array.itemsize
            
    #         if key == "Xt_train":
    #             num_xt_train = array.shape[0] if hasattr(array, 'shape') else len(array)
    #             if input_dim is None:
    #                 input_dim = array.shape[1]
    #         elif key == "yt_train":
    #             num_yt_train = array.shape[0] if hasattr(array, 'shape') else len(array)
    #         elif key == "Xt_weight":
    #             num_xt_weight = array.shape[0] if hasattr(array, 'shape') else len(array)
    #         elif key == "Xs_train":
    #             num_xs_train = array.shape[0] if hasattr(array, 'shape') else len(array)
    #         elif key == "ys_train":
    #             num_ys_train = array.shape[0] if hasattr(array, 'shape') else len(array)
    #         elif key == "Xs_weight":
    #             num_xs_weight = array.shape[0] if hasattr(array, 'shape') else len(array) 
            
    # if device.type == 'cuda':
    #     torch.cuda.reset_peak_memory_stats(cuda_idx)


    # Initialize the loss
    mmd_calculator = MMDDistance(
        task_type=data_params.train_data["task_type"],
        gamma=1e-1,
        cond_mmd_coef=0,
        cuda_idx=cuda_idx,
    )

    # Initialize the model
    model = initialize_model(model_params, data_params, device)
    
    # total_params = sum(p.numel() for p in model.parameters())
    # total_trainable_params = sum(
    #     p.numel() for p in model.parameters() if p.requires_grad
    # )

    # flops = 0.0
    # if input_dim is not None and input_dim > 0:
    #     input_tensor = torch.randn(1, input_dim).to(device) 
    #     try:
    #         flops, _ = profile(model, inputs=(input_tensor, ), verbose=False)
    #     except Exception as e:
    #         flops = 0.0
    #         if training_params.verbose:
    #              print(f"Warning: FLOPs calculation failed with thop.profile. Error: {e}")

    # Initialize the optimizer
    optimizer = optim.Adam(model.parameters(), lr=training_params.lr)

    # Initialize the training log
    train_log = {
        "train_loss": [],
    }

    # Train the model
    # start_time_training = time.time()
    for epoch in range(training_params.epochs):
        train_loss = train_epoch_single_cls(
            model=model,
            optimizer=optimizer,
            mmd_calculator=mmd_calculator,
            data_params=data_params,
            manifold_coef=training_params.manifold_coef,
            mmd_coef=training_params.cond_mmd_coef,
        )
        train_log["train_loss"].append(train_loss)

        if training_params.verbose:
            print_epoch_res(
                epoch=epoch,
                train_loss=train_loss,
            )
    # end_time_training = time.time()
    # evalutate the performance on the training set
    X_train, y_train, X_weight = (
        data_params.train_data["Xt_train"],
        data_params.train_data["yt_train"],
        data_params.train_data["Xt_weight"],
    )
    X_train_tensor = torch.Tensor(X_train).to(device)
    final_perf = val_epoch_single_cls(
        model=model,
        X_val_tensor=X_train_tensor,
        X_weight=X_weight,
        source_model=validation_params.val_model,
        expected_label=expected_label,
    )
    model.eval()

    # end_time_total = time.time()
    # total_time = end_time_total - start_time_total
    # training_time = end_time_training - start_time_training

    
    # peak_vram_mb = "N/A"
    # if device.type == 'cuda':
    #     peak_vram_bytes = torch.cuda.max_memory_allocated(cuda_idx)
    #     peak_vram_mb = peak_vram_bytes / (1024 * 1024)
        
    # data_size_kb = data_size_bytes / (1024)


    # print("\n📊 Training and Resource Statistics:")
    # print(f" Total Trainable Parameters: {total_trainable_params:,}")
    # print(f" FLOPs (per sample): {flops / 1_000_000:.4f} M (MegaFLOPs)")
    # print(f" Total Adaptation Time: {total_time:.4f} seconds")
    # print(f" (Training Loop Time: {training_time:.4f} seconds)")
    # print(f" Training Data Size: {data_size_kb:.2f} KB (Estimated RAM)")
    # if device.type == 'cuda':
    #     print(f" Peak VRAM (GPU RAM): {peak_vram_mb:.2f} MB")
    # else:
    #     print(" VRAM/GPU memory not applicable (running on CPU)")
    
    # print("\n📏 Specification Size Statistics:")
    # print(f" Target Domain (Xt_train): {num_xt_train} samples")
    # if num_yt_train > 0:
    #     print(f" Target Labels (yt_train): {num_yt_train} samples")
    # if num_xt_weight > 0:
    #     print(f" Target Weights (Xt_weight): {num_xt_weight} samples")
    # print(f" Source Domain (Xs_train): {num_xs_train} samples")
    # if num_ys_train > 0:
    #     print(f" Source Labels (ys_train): {num_ys_train} samples")
    # if num_xs_weight > 0:
    #     print(f" Source Weights (Xs_weight): {num_xs_weight} samples")

    return model, train_log, final_perf


def initialize_device(cuda_idx: Optional[int] = None):
    cuda_idx = allocate_cuda_idx() if cuda_idx is None else cuda_idx
    device = choose_device(cuda_idx=cuda_idx)
    return device, cuda_idx


def initialize_model(model_params: ModelParams, data_params: DataParams, device: Any):
    input_dim = data_params.train_data["Xt_train"].shape[1]
    output_dim = data_params.train_data["Xs_train"].shape[1]
    if model_params.train_model_type == "linear":
        model = TableLinear(input_dim=input_dim, output_dim=output_dim).to(device)
    elif model_params.train_model_type == "table_linear":
        model = TableLinearWithActivation(
            input_dim=input_dim,
            output_dim=output_dim,
        ).to(device)
    elif model_params.train_model_type == "two_layer_table_linear":
        if model_params.hidden_dim_strategy == "average":
            hidden_dim = (input_dim + output_dim) // 2
        elif model_params.hidden_dim_strategy == "double_input":
            hidden_dim = input_dim * 2
        elif model_params.hidden_dim_strategy == "sqrt":
            hidden_dim = int((input_dim * output_dim) ** 0.5)
        model = TwoLayerTableLinearWithActivation(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        ).to(device)
    else:
        raise NotImplementedError(
            f"Model type {model_params.train_model_type} not implemented."
        )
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
    loss, mmd_loss, cond_mmd_loss = mmd_calculator._compute_total_mmd(
        user_X=Xt_aligned,
        user_weight=data_params.train_data["Xt_weight"],
        user_y=data_params.train_data["yt_train"],
        target_X=data_params.train_data["Xs_train"],
        target_weight=data_params.train_data["Xs_weight"],
        target_y=data_params.train_data["ys_train"],
    )
    if manifold_coef > 0:
        laplacian_regularizer = calculate_laplacian_regularizer(Xt_train, Xt_aligned)
        loss += manifold_coef * laplacian_regularizer

    loss.backward()
    optimizer.step()
    return loss.item()


def train_epoch_single_cls(
    model: Any,
    optimizer: Optimizer,
    mmd_calculator: MMDDistance,
    data_params: DataParams,
    manifold_coef: float = 0,
    mmd_coef: float = 10,
):
    optimizer.zero_grad()
    Xt_train = data_params.train_data["Xt_train"]
    Xt_aligned = model(Xt_train)
    loss = mmd_coef * mmd_calculator._compute_mmd(
        user_X=Xt_aligned,
        user_weight=data_params.train_data["Xt_weight"],
        target_X=data_params.train_data["Xs_train"],
        target_weight=data_params.train_data["Xs_weight"],
    )
    if manifold_coef > 0:
        laplacian_regularizer = calculate_laplacian_regularizer(Xt_train, Xt_aligned)
        loss += manifold_coef * laplacian_regularizer

    loss.backward()
    optimizer.step()
    return loss.item()


def val_epoch(
    model: Any,
    X_val_tensor: Any,
    y_val: Any,
    source_model: Any,
    class_mapping_arr: np.ndarray,
    task_type: str,
    weight: Any = None,
):
    model.eval()
    with torch.no_grad():
        x_val_aligned = model(X_val_tensor)
        x_val_aligned = x_val_aligned.detach().cpu().numpy()
        y_val_pred = source_model.predict_proba(x_val_aligned)
        val_loss = evaluate_loss(
            task_type=task_type, y_true=y_val, y_predict=y_val_pred, weight=weight, model_classes=class_mapping_arr
        )
    model.train()
    return val_loss


def val_epoch_single_cls(
    model: Any,
    X_val_tensor: Any,
    X_weight: Any,
    source_model: Any,
    expected_label: int,
):
    model.eval()
    with torch.no_grad():
        x_val_aligned = model(X_val_tensor)
        x_val_aligned = x_val_aligned.detach().cpu().numpy()
        y_val_pred = source_model.predict(x_val_aligned)
        # calculate the weighted val_loss, considering the sample weight
        val_loss = np.average(
            y_val_pred == expected_label, weights=X_weight[0].cpu().numpy()
        )
    model.train()
    return val_loss


def print_epoch_res(
    epoch, train_loss, val_perf=None, smoothed_val_perf=None, test_perf=None, patience_counter=None
):
    fmt_train_loss = f"{train_loss:.4f}"
    fmt_val_perf = f"{val_perf:.4f}" if val_perf is not None else "None"
    fmt_smoothed_val_perf = (
        f"{smoothed_val_perf:.4f}" if smoothed_val_perf is not None else "None"
    )
    fmt_test_perf = f"{test_perf:.4f}" if test_perf is not None else "None"

    basic_str = f"Epoch: {epoch} \t| Train loss: {fmt_train_loss}"
    if val_perf is not None:
        basic_str += f" \t| val perf: {fmt_val_perf}"
    if smoothed_val_perf is not None:
        basic_str += f" \t| smoothed val perf: {fmt_smoothed_val_perf}"
    if test_perf is not None:
        basic_str += f" \t| test perf: {fmt_test_perf}"
    basic_str += f" | patience: {patience_counter}"
    print(basic_str)


#######################
# DERIVATIVE FUNCTION #
#######################


def train_mapping_from_spec(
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
    model, train_log = train_mapping(
        data_params=data_params,
        model_params=model_params,
        training_params=training_params,
        validation_params=validation_params,
        initial_model=initial_model,
    )
    return model, train_log


def get_cls_transfer_mat_from_spec(
    spec_info: SpecInfo,
    val_data: dict,
    test_data: dict,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
) -> tuple:
    from thop import profile
    
    start_time_total = time.time()
    
    # Initialize the device
    device, cuda_idx = initialize_device(cuda_idx=training_params.cuda_idx)
    training_params.cuda_idx = cuda_idx

    # Transform the specification information to input data
    data_params = transform_spec_to_input(spec_info, val_data, test_data, device)

    # get the class ratio
    tgt_cls_ratio = get_cls_ratio_from_data_paras(data_params)

    # Initialize the cls transfer matrix
    n_classes_source = len(set(data_params.train_data["ys_train"].detach().cpu().numpy()))
    n_classes_target = len(set(data_params.train_data["yt_train"].detach().cpu().numpy()))
    cls_transfer_mat = np.zeros((n_classes_source, n_classes_target))
    
    data_size_bytes = 0
    input_dim = None
    
    num_xt_train = 0
    num_yt_train = 0
    num_xt_weight = 0
    num_xs_train = 0
    num_ys_train = 0
    num_xs_weight = 0
    
    for key in ["Xt_train", "Xt_weight", "Xs_train", "yt_train", "ys_train", "Xs_weight"]:
        if key in data_params.train_data:
            array = data_params.train_data[key]
            
            if isinstance(array, torch.Tensor):
                data_size_bytes += array.numel() * array.element_size()
            elif hasattr(array, 'size') and hasattr(array, 'itemsize'):
                data_size_bytes += array.size * array.itemsize
            
            if key == "Xt_train":
                num_xt_train = array.shape[0] if hasattr(array, 'shape') else len(array)
                if input_dim is None:
                    input_dim = array.shape[1]
            elif key == "yt_train":
                num_yt_train = array.shape[0] if hasattr(array, 'shape') else len(array)
            elif key == "Xt_weight":
                num_xt_weight = array.shape[0] if hasattr(array, 'shape') else len(array)
            elif key == "Xs_train":
                num_xs_train = array.shape[0] if hasattr(array, 'shape') else len(array)
            elif key == "ys_train":
                num_ys_train = array.shape[0] if hasattr(array, 'shape') else len(array)
            elif key == "Xs_weight":
                num_xs_weight = array.shape[0] if hasattr(array, 'shape') else len(array)
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(cuda_idx)
    
    temp_model = initialize_model(model_params, data_params, device)
    total_params = sum(p.numel() for p in temp_model.parameters())
    total_trainable_params = sum(
        p.numel() for p in temp_model.parameters() if p.requires_grad
    )
    
    flops = 0.0
    if input_dim is not None and input_dim > 0:
        input_tensor = torch.randn(1, input_dim).to(device)
        try:
            flops, _ = profile(temp_model, inputs=(input_tensor, ), verbose=False)
        except Exception as e:
            flops = 0.0
            if training_params.verbose:
                logger.warning(f"FLOPs calculation failed with thop.profile. Error: {e}")
    
    del temp_model  # NOTE: See inline context for this implementation detail.

    def _train_single_mapping_task(i, j):
        logger.info(f"Training mapping from class {j} to class {i}")
        current_data_params = filter_data_params(data_params, i, j)  # NOTE: See inline context for this implementation detail.
        _, _, test_perf = train_mapping_single_cls(
            data_params=current_data_params,
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            expected_label=i,
        )
        return i, j, test_perf

    start_time_parallel = time.time()
    
    # Create a pool of 4 processes to execute the tasks in parallel
    results = Parallel(n_jobs=4)(
        delayed(_train_single_mapping_task)(i, j)
        for i, j in product(range(n_classes_source), range(n_classes_target))
    )
    
    end_time_parallel = time.time()

    for i, j, test_perf in results:
        cls_transfer_mat[i, j] = test_perf  # NOTE: See inline context for this implementation detail.
    
    end_time_total = time.time()
    
    total_time = end_time_total - start_time_total
    parallel_training_time = end_time_parallel - start_time_parallel
    
    peak_vram_mb = "N/A"
    if device.type == 'cuda':
        peak_vram_bytes = torch.cuda.max_memory_allocated(cuda_idx)
        peak_vram_mb = peak_vram_bytes / (1024 * 1024)
    
    data_size_kb = data_size_bytes / 1024
    
    num_mapping_tasks = n_classes_source * n_classes_target
    
    print("\n" + "="*80)
    print("📊 Class Transfer Matrix Training Statistics")
    print("="*80)
    
    print("\n🔢 Task Information:")
    print(f" Number of Source Classes: {n_classes_source}")
    print(f" Number of Target Classes: {n_classes_target}")
    print(f" Total Mapping Tasks: {num_mapping_tasks} ({n_classes_source} × {n_classes_target})")
    
    print("\n🧠 Model Statistics:")
    print(f" Total Parameters: {total_params:,}")
    print(f" Trainable Parameters: {total_trainable_params:,}")
    print(f" FLOPs (per sample): {flops / 1_000_000:.4f} M (MegaFLOPs)")
    
    print("\n⏱️  Time Statistics:")
    print(f" Total Adaptation Time: {total_time:.4f} seconds")
    print(f" Parallel Training Time: {parallel_training_time:.4f} seconds")
    
    print("\n💾 Memory Statistics:")
    print(f" Original Training Data Size: {data_size_kb:.2f} KB (Estimated RAM)")
    if device.type == 'cuda':
        print(f" Peak VRAM (GPU RAM): {peak_vram_mb:.2f} MB")
    else:
        print(" VRAM/GPU memory not applicable (running on CPU)")
    
    print("\n📏 Original Specification Size:")
    print(f" Target Domain (Xt_train): {num_xt_train} samples")
    if num_yt_train > 0:
        print(f" Target Labels (yt_train): {num_yt_train} samples")
    if num_xt_weight > 0:
        print(f" Target Weights (Xt_weight): {num_xt_weight} samples")
    print(f" Source Domain (Xs_train): {num_xs_train} samples")
    if num_ys_train > 0:
        print(f" Source Labels (ys_train): {num_ys_train} samples")
    if num_xs_weight > 0:
        print(f" Source Weights (Xs_weight): {num_xs_weight} samples")
    
    
    print("="*80)

    return cls_transfer_mat, tgt_cls_ratio


def get_cls_ratio_from_data_paras(data_params: DataParams):
    yt_train = data_params.train_data["yt_train"]
    xt_weight = data_params.train_data["Xt_weight"]
    n_classes = len(set(yt_train.detach().cpu().numpy()))
    cls_ratio = np.zeros(n_classes)
    for i in range(n_classes):
        # consider the sample weight
        cls_ratio[i] = (yt_train == i).sum().item() * xt_weight[
            0, yt_train == i
        ].sum().item()
    cls_ratio = cls_ratio / cls_ratio.sum()
    return cls_ratio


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
    ys_train = source_spec.get_y()
    Xs_weight = source_spec.get_beta()  # todo: normalization?
    Xt_train = target_spec.get_z()
    yt_train = target_spec.get_y()
    Xt_weight = target_spec.get_beta()

    Xs_train, ys_train, Xt_train, yt_train = (
        torch.Tensor(Xs_train).to(device),
        torch.Tensor(ys_train).to(device),
        torch.Tensor(Xt_train).to(device),
        torch.Tensor(yt_train).to(device),
    )
    Xs_weight, Xt_weight = (
        torch.Tensor(Xs_weight).to(device).reshape(1, -1),
        torch.Tensor(Xt_weight).to(device).reshape(1, -1),
    )

    data = {
        "Xs_train": Xs_train,
        "Xs_weight": Xs_weight,
        "ys_train": ys_train,
        "Xt_train": Xt_train,
        "Xt_weight": Xt_weight,
        "yt_train": yt_train,
        "task_type": task_type,
    }

    data_params = DataParams(
        train_data=data,
        val_data=val_data,
        test_data=test_data,
        class_mapping_arr=class_mapping_arr,
    )
    return data_params


def filter_data_params(
    data_params: DataParams, selected_src_cls: int, selected_tgt_cls: int
):
    new_data_params = deepcopy(data_params)
    Xs_train, ys_train = (
        new_data_params.train_data["Xs_train"],
        new_data_params.train_data["ys_train"],
    )
    Xt_train, yt_train = (
        new_data_params.train_data["Xt_train"],
        new_data_params.train_data["yt_train"],
    )
    Xs_weight, Xt_weight = (
        new_data_params.train_data["Xs_weight"],
        new_data_params.train_data["Xt_weight"],
    )

    src_indices = torch.where(ys_train == selected_src_cls)[0]  # NOTE: See inline context for this implementation detail.
    Xs_train_filtered = Xs_train[src_indices]
    ys_train_filtered = ys_train[src_indices]
    Xs_weight_filtered = Xs_weight[:, src_indices]  # NOTE: See inline context for this implementation detail.

    tgt_indices = torch.where(yt_train == selected_tgt_cls)[
        0
    ]  # NOTE: See inline context for this implementation detail.
    Xt_train_filtered = Xt_train[tgt_indices]
    yt_train_filtered = yt_train[tgt_indices]
    Xt_weight_filtered = Xt_weight[:, tgt_indices]  # NOTE: See inline context for this implementation detail.

    new_data_params.train_data["Xs_train"] = Xs_train_filtered
    new_data_params.train_data["ys_train"] = ys_train_filtered
    new_data_params.train_data["Xt_train"] = Xt_train_filtered
    new_data_params.train_data["yt_train"] = yt_train_filtered
    new_data_params.train_data["Xs_weight"] = Xs_weight_filtered
    new_data_params.train_data["Xt_weight"] = Xt_weight_filtered

    return new_data_params


def train_mapping_from_data(
    source_data: dict,
    target_data: dict,
    class_mapping_arr: np.ndarray,
    model_params: ModelParams,
    training_params: TrainingParams,
    validation_params: ValidationParams,
    initialize_model: Optional[nn.Module] = None,
):
    # Initialize the device
    device, cuda_idx = initialize_device(cuda_idx=training_params.cuda_idx)
    training_params.cuda_idx = cuda_idx

    # Transform the data to input
    data_params = transform_data_to_input(
        source_data=source_data,
        target_data=target_data,
        class_mapping_arr=class_mapping_arr,
        device=device,
    )

    # Train the model
    model, train_log = train_mapping(
        data_params=data_params,
        model_params=model_params,
        training_params=training_params,
        validation_params=validation_params,
        initial_model=initialize_model,
    )
    return model, train_log


def transform_data_to_input(
    source_data: dict,
    target_data: dict,
    class_mapping_arr: np.ndarray,
    device,
    max_sample=5000,
):
    Xs_train, ys_train = source_data["X_train"], source_data["y_train"]
    Xt_train, yt_train = target_data["X_train"], target_data["y_train"]
    task_type = source_data["task_type"]

    if Xs_train.shape[0] > max_sample:
        source_sample_res = sample_labeled_data(
            task_type=task_type,
            X_train=Xs_train,
            y_train=ys_train,
            n_samples=max_sample,
        )
        Xs_train, ys_train = source_sample_res["X_train"], source_sample_res["y_train"]
    if Xt_train.shape[0] > max_sample:
        target_sample_res = sample_labeled_data(
            task_type=task_type,
            X_train=Xt_train,
            y_train=yt_train,
            n_samples=max_sample,
        )
        Xt_train, yt_train = target_sample_res["X_train"], target_sample_res["y_train"]

    Xs_train, ys_train, Xt_train, yt_train = (
        torch.Tensor(Xs_train).to(device),
        torch.Tensor(ys_train).to(device),
        torch.Tensor(Xt_train).to(device),
        torch.Tensor(yt_train).to(device),
    )
    Xs_weight = torch.ones(Xs_train.shape[0], device=device).reshape(1, -1)
    Xt_weight = torch.ones(Xt_train.shape[0], device=device).reshape(1, -1)
    Xs_total_weight = Xs_weight.sum()
    Xt_total_weight = Xt_weight.sum()

    Xs_weight = Xs_weight / Xs_total_weight
    Xt_weight = Xt_weight / Xt_total_weight

    data = {
        "Xs_train": Xs_train,
        "Xs_weight": Xs_weight,
        "ys_train": ys_train,
        "Xt_train": Xt_train,
        "Xt_weight": Xt_weight,
        "yt_train": yt_train,
        "task_type": task_type,
    }

    val_data = {
        "val_X": Xt_train,
        "val_y": yt_train,
    }
    test_data = {
        "test_X": target_data["X_test"],
        "test_y": target_data["y_test"],
    }

    data_params = DataParams(
        train_data=data,
        val_data=val_data,
        test_data=test_data,
        class_mapping_arr=class_mapping_arr,
    )
    return data_params
