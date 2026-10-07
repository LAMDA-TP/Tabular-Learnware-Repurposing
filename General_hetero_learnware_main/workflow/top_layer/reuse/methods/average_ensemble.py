from typing import List
from .best_validation import BestValidationReuser
from ...utils import ModelBundle
from ....core_layer import PartialSampleDetails

class AverageEnsembleReuser(BestValidationReuser):
    """Average all available learnware model predictions."""

    def __init__(
        self,
        model_bundle_list: List[ModelBundle],
        ensemble_with_user_model_method="average",
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        verbose: bool = False,
    ):
        """
        Initialize an average-ensemble reuser.

        Args:
            model_bundle_list: Candidate source model bundles.
            ensemble_with_user_model_method: User-model ensembling strategy.
            verbose: Whether to print debug details.
        """
        super().__init__(model_bundle_list, ensemble_with_user_model_method, partial_sample_details, verbose)
        self.DEFAULT_N_TOP_MODELS = len(model_bundle_list) 
