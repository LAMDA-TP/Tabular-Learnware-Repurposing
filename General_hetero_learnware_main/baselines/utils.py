from sklearn.metrics import accuracy_score, mean_squared_error
import numpy as np
from typing import Union
import torch
import math


def convert_to_numpy(array: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Converts input array to a numpy array.

    Parameters:
    array (Union[np.ndarray, torch.Tensor]): Input array which can be either a numpy array or a PyTorch tensor.

    Returns:
    np.ndarray: Converted numpy array.

    Raises:
    TypeError: If the input array type is not supported.
    """
    if isinstance(array, np.ndarray):
        return array
    try:
        return array.detach().cpu().numpy()  # Assuming array is a PyTorch tensor.
    except AttributeError:
        print(f"Current array: {array}")
        raise TypeError(
            f"Unsupported type for array. Expected numpy.ndarray or torch.Tensor, currently got {type(array)}."
        )


def evaluate_loss(
    task_type: str,
    y_true: Union[np.ndarray, torch.Tensor],
    y_predict: Union[np.ndarray, torch.Tensor],
    model_classes: Union[list, dict] = None,
    weight: Union[np.ndarray, torch.Tensor] = None,
) -> None:
    """
    Evaluates and prints the loss based on the task type, and handles predictions that are labels or probabilities.
    Supports numpy arrays and tensors as input formats.

    Parameters:
    task_type (str): Type of task, "classification" or "regression".
    y_true (Union[np.ndarray, torch.Tensor]): True labels or values.
    y_predict (Union[np.ndarray, torch.Tensor]): Predicted probabilities (for classification) or predicted values (for regression).
    model_classes (Union[list, dict], optional): Class mapping, can be either:
        - a list where index maps to class label
        - a dict where key is the original value and value is the mapped value
    weight (Union[np.ndarray, torch.Tensor], optional): Sample weights.

    Returns:
    float: The evaluation metric (accuracy for classification or RMSE for regression).

    Raises:
    ValueError: If the task type is unsupported or the prediction shape is unexpected in classification.
    """
    y_true = convert_to_numpy(y_true)
    y_predict = convert_to_numpy(y_predict)
    if weight is not None:
        weight = convert_to_numpy(weight)
    else:
        # generate uniform weight
        weight = np.ones_like(y_true) / len(y_true)

    if task_type == "classification":
        if y_predict.ndim == 2 and y_predict.shape[1] > 1:
            # y_predict is a probability matrix
            y_pred_labels = np.argmax(y_predict, axis=1)
            y_pred_labels = [int(i) for i in y_pred_labels]
            if model_classes is not None:
                if isinstance(model_classes, list):
                    y_pred_labels = [model_classes[i] for i in y_pred_labels]
                elif isinstance(model_classes, dict):
                    y_pred_labels = [model_classes[i] if i in model_classes else i for i in y_pred_labels]
            y_pred_labels = np.array(y_pred_labels)
        elif y_predict.ndim == 1 or (y_predict.ndim == 2 and y_predict.shape[1] == 1):
            # y_predict is class labels
            y_pred_labels = np.squeeze(y_predict)
        else:
            raise ValueError("Unexpected shape for y_predict in classification.")

        accuracy = accuracy_score(y_true, y_pred_labels, sample_weight=weight)

        return accuracy
    elif task_type == "regression":
        rmse = math.sqrt(mean_squared_error(y_true, y_predict, sample_weight=weight))
        return rmse
    else:
        raise ValueError(
            "Unsupported task type. `task_type` must be 'classification' or 'regression'."
        )


def evaluate_ensemble(predictions, y_test):
    ensemble_prediction = np.mean(predictions, axis=0)
    ensemble_prediction = np.argmax(ensemble_prediction, axis=-1)
    performance = evaluate_loss("classification", y_test, ensemble_prediction)
    return performance

def evaluate_ensemble_given_class_mapping(predictions, y_test, class_mapping_arr):
    ensemble_prediction = np.mean(predictions, axis=0)
    ensemble_prediction = np.argmax(ensemble_prediction, axis=-1)
    ensemble_prediction = np.array([class_mapping_arr[i] for i in ensemble_prediction])
    performance = evaluate_loss("classification", y_test, ensemble_prediction)
    return performance
