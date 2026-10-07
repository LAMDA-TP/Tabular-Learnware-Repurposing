from typing import Dict, Any, Tuple, List
import numpy as np
from ..base import BaseReuser
from ...utils import ModelBundle, DataBundle
from ....core_layer import PartialSampleDetails

class BestValidationReuser(BaseReuser):
    """Select top-performing source models based on validation performance."""

    DEFAULT_N_TOP_MODELS = 1

    def __init__(
        self,
        model_bundle_list: List[ModelBundle],
        ensemble_with_user_model_method="average",
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        verbose: bool = False,
    ):
        """
        Initialize the best-validation reuser.

        Args:
            model_bundle_list: Candidate source model bundles.
            ensemble_with_user_model_method: User-model ensembling strategy.
            verbose: Whether to print debug details.
        """
        super().__init__(model_bundle_list, partial_sample_details, verbose=verbose)
        self.ensemble_with_user_model_method = ensemble_with_user_model_method

    def fit_learnware(self, validation_data: DataBundle, **kwargs) -> None:
        """
        Fit by ranking models on validation performance.

        Args:
            validation_data: Validation bundle.
            n_top_models: Number of top models to keep (default is 1).
        """
        n_top_models = kwargs.get("n_top_models", self.DEFAULT_N_TOP_MODELS)
        self.fit_info = self._fit_best_validation_performance(
            validation_data, n_top_models=n_top_models
        )

    def predict_learnware(self, test_data: DataBundle) -> np.ndarray:
        """
        Predict by averaging selected top-model outputs.

        Args:
            test_data: Test bundle.

        Returns:
            np.ndarray: Ensemble prediction probabilities.
        """
        return self._predict_best_validation_performance(test_data)

    def _fit_best_validation_performance(
        self, validation_data: DataBundle, n_top_models: int = 3
    ) -> Dict[str, Any]:
        """
        Find the top `n_top_models` according to validation performance.

        Args:
            validation_data: Validation bundle.
            n_top_models: Number of models to select.

        Returns:
            Dict: Fit metadata with selected model bundles.
        """
        validation_performances = [
            self._get_validation_performance(model_bundle, validation_data)
            for model_bundle in self.model_bundle_list
        ]

        best_model_idxes = np.argsort(validation_performances)[-n_top_models:]

        best_model_bundles = [self.model_bundle_list[i] for i in best_model_idxes]

        fit_info = {
            "best_model_bundles": best_model_bundles,
        }
        return fit_info

    def _predict_best_validation_performance(self, test_data: DataBundle) -> np.ndarray:
        """
        Run inference with selected models and average the probabilities.

        Args:
            test_data: Test bundle.

        Returns:
            np.ndarray: Ensemble prediction probabilities.
        """
        best_model_bundles = self.fit_info["best_model_bundles"]
        prediction_list = []
        for model_bundle in best_model_bundles:
            predictions, labels = self._get_source_model_predictions(
                model_bundle, test_data.X
            )
            prediction_list.append(predictions)
        learnware_predictions = np.array(prediction_list)
        learnware_predictions = np.mean(learnware_predictions, axis=0)
        return learnware_predictions
