from .methods import AverageEnsembleReuser
from ...core_layer import PartialSampleDetails


class ReuserFactory:
    LEARNWARE_ASSEMBLE_METHODS = [
        "average ensemble",
    ]

    ENSEMBLE_WITH_USER_MODEL_METHODS = ["average"]

    @classmethod
    def create_reuser(
        cls,
        method_name,
        model_bundle_list,
        ensemble_with_user_model_method="average",
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        # user_task_name="",
        verbose: bool = False,
        **kwargs,
    ):
        """
        Build a reuser instance from a method name.

        Args:
            method_name: Reuse method name.
            model_bundle_list: Candidate source model bundles.
            ensemble_with_user_model_method: User-model ensembling method.

        Returns:
            BaseReuser: Configured reuser instance.
        """
        cls._check_learnware_assemble_method(method_name)
        cls._check_ensemble_with_user_model_method(ensemble_with_user_model_method)

        if method_name == "average ensemble":
            return AverageEnsembleReuser(
                model_bundle_list=model_bundle_list,
                ensemble_with_user_model_method=ensemble_with_user_model_method,
                partial_sample_details=partial_sample_details,
                verbose=verbose,
            )

    @classmethod
    def _check_learnware_assemble_method(cls, learnware_assemble_method: str):
        if learnware_assemble_method in cls.LEARNWARE_ASSEMBLE_METHODS:
            return True
        else:
            raise ValueError(
                f"Unsupported learnware assemble method: {learnware_assemble_method}. Supported methods are: {cls.LEARNWARE_ASSEMBLE_METHODS}"
            )

    @classmethod
    def _check_ensemble_with_user_model_method(
        cls, ensemble_with_user_model_method: str
    ):
        if ensemble_with_user_model_method in cls.ENSEMBLE_WITH_USER_MODEL_METHODS:
            return True
        else:
            raise ValueError(
                f"Unsupported ensemble with user model method: {ensemble_with_user_model_method}. Supported methods are: {cls.ENSEMBLE_WITH_USER_MODEL_METHODS}"
            )
