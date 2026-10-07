from typing import List, Tuple, Dict, Any
from ..utils import ModelBundle, DataBundle
import numpy as np
from ...core_layer import get_source_model_prediction, PartialSampleDetails
from ....baselines import evaluate_loss
from abc import ABC, abstractmethod

class BaseReuser(ABC):
    """Base class for learnware reusers."""
    
    ENSEMBLE_WITH_USER_MODEL_METHODS = ["average"]

    def __init__(
        self,
        model_bundle_list: List[ModelBundle],
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        task_type: str = "classification",
        verbose: bool = False,
    ):
        """
        Initialize a reusable model combiner.

        Args:
            model_bundle_list: Candidate learnware model bundles.
            task_type: Task type, either "classification" or "regression".
            verbose: Whether to print debug details.
        """
        self.model_bundle_list = model_bundle_list
        self.task_type = task_type
        self.fit_info = {}
        self.verbose = verbose
        self.partial_sample_details = partial_sample_details
        if not model_bundle_list:
            raise ValueError("model_bundle_list must not be empty.")
        if task_type not in ["classification", "regression"]:
            raise ValueError(f"Unsupported task type: {task_type}")

    @abstractmethod
    def fit_learnware(self, validation_data: DataBundle, **kwargs) -> Dict[str, Any]:
        """Fit learnware-specific reuse parameters on validation data."""
        pass

    @abstractmethod
    def predict_learnware(self, test_data: DataBundle) -> np.ndarray:
        """Predict using learnware models before optional user-model ensembling."""
        pass
    
    def fit(self, validation_data: DataBundle, **kwargs) -> None:
        self.fit_learnware(validation_data, **kwargs)
    
    def predict(
        self, test_data: DataBundle, user_predictions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict final outputs and return both final and learnware-only predictions.

        Args:
            test_data: Evaluation data bundle.
            user_predictions: Optional user-model probabilities.

        Returns:
            tuple: (final_predictions, learnware_predictions)
        """
        learnware_predictions = self.predict_learnware(test_data)
        if user_predictions is None:
            final_predictions = learnware_predictions
        else:
            if self.ensemble_with_user_model_method == "average":
                final_predictions = self._ensemble_learnware_and_user_predictions(
                    learnware_predictions, user_predictions
                )
            else:
                raise ValueError(
                    "Unsupported ensemble_with_user_model_method: "
                    f"{self.ensemble_with_user_model_method}"
                )
        return final_predictions, learnware_predictions

    def get_performance(self, predictions: np.ndarray, test_data: DataBundle) -> float:
        """
        Compute task performance with the project-wide loss/eval utility.

        Args:
            predictions: Prediction probabilities.
            test_data: Ground-truth bundle.

        Returns:
            float: Performance score.
        """
        y_test = test_data.y
        performance = evaluate_loss(
            task_type="classification",
            y_true=y_test,
            y_predict=predictions,
            model_classes=None,
        )
        return performance

    def _get_source_models_performance(
        self,
        validation_data: DataBundle,
    ):
        performances = []
        for model_bundle in self.model_bundle_list:
            performance = self._get_validation_performance(
                model_bundle, validation_data
            )
            performances.append(performance)
        return performances

    def _get_validation_performance(
        self, model_bundle: ModelBundle, validation_data: DataBundle
    ) -> float:
        """
        Evaluate one source model on validation data.

        Args:
            model_bundle: Source model with mapping info.
            validation_data: Validation bundle.

        Returns:
            float: Validation performance.
        """
        predictions, _ = self._get_source_model_predictions(
            model_bundle, validation_data.X
        )
        performance = evaluate_loss(
            task_type=self.task_type,
            y_true=validation_data.y,
            y_predict=predictions,
            weight=validation_data.weights,
        )
        return performance

    def _get_source_model_predictions(
        self, model_bundle: ModelBundle, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run mapped source-model inference and produce labels.

        Args:
            model_bundle: Source model with mapping info.
            X: Input features.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (probabilities, predicted_labels)
        """
        predictions = get_source_model_prediction(
            source_model=model_bundle.source_model,
            Xt_test=X,
            align_model=model_bundle.feature_aligned_model,
            task_type="classification",
            class_mapping_arr=model_bundle.class_mapping,
        )
        labels = np.argmax(predictions, axis=1)
        return predictions, labels

    def _ensemble_learnware_and_user_predictions(
        self,
        learnware_predictions: np.ndarray,
        user_predictions: np.ndarray,
    ) -> np.ndarray:
        # check shape
        if learnware_predictions.shape != user_predictions.shape:
            raise ValueError(
                "Prediction shape mismatch: {} vs {}".format(
                    learnware_predictions.shape, user_predictions.shape
                )
            )
        if self.ensemble_with_user_model_method == "average":
            final_predictions = np.mean([learnware_predictions, user_predictions], axis=0)
        return final_predictions

    def _get_databundle_values(self, databundle: DataBundle):
        weights, samples, labels = (
            databundle.weights,
            databundle.X,
            databundle.y,
        )
        return weights, samples, labels

    def _get_augment_data(self, data: DataBundle) -> np.ndarray:
        y_preds = self.predict_learnware(data)
        return np.concatenate((data.X, y_preds), axis=1)
