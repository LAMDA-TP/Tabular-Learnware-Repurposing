from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
from ..core_layer import PartialSampleDetails
from ...benchmarks import LearnwareBenchmark
import unittest
from tqdm import tqdm
from ...core.specification import LabeledSpecificationCLS


@dataclass
class ModelBundle:
    """Bundle source-model artifacts used in recommendation and reuse.

    Attributes
    ----------
    source_model : Any
        Trained source model.
    feature_aligned_model : nn.Module
        Feature mapping model from user space to source space.
    class_mapping : np.ndarray
        Class mapping from user labels to source labels.
    """

    source_model: Any
    feature_aligned_model: nn.Module
    class_mapping: np.ndarray
    model_name: str = None


@dataclass
class DataBundle:
    """Data container for model fitting/evaluation.

    Attributes
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        Labels of shape (n_samples,).
    weights : Optional[np.ndarray]
        Optional sample weights of shape (n_samples,), default None.
    """

    X: np.ndarray
    y: np.ndarray
    weights: Optional[np.ndarray] = None


class DataBundleManager:
    """
    Provide validation/test bundles in either raw-data or RKME form.
    """

    DATA_TYPE_LIST = ["raw", "rkme"]

    def __init__(self, dataloader_name: str, cuda_idx: int = 0):
        self.benchmark = LearnwareBenchmark(
            dataloader_name=dataloader_name, cuda_idx=cuda_idx
        )

    def get_validation_data(
        self,
        task_name: str,
        partial_sample_details: PartialSampleDetails,
        data_type: str = "raw",
    ):
        if data_type not in self.DATA_TYPE_LIST:
            raise ValueError(
                f"Invalid data type: {data_type}, must be one of {self.DATA_TYPE_LIST}"
            )
        if data_type == "raw":
            return self._get_validation_data_raw(task_name, partial_sample_details)
        elif data_type == "rkme":
            return self._get_validation_data_rkme(task_name, partial_sample_details)

    def get_test_data(
        self,
        task_name: str,
    ) -> DataBundle:
        data_info = self.benchmark.get_data(task_name)
        X_test, y_test = data_info["X_test"], data_info["y_test"]
        data_bundle = DataBundle(X_test, y_test, None)
        return data_bundle

    def _get_validation_data_raw(
        self, task_name: str, partial_sample_details: PartialSampleDetails
    ) -> DataBundle:
        if partial_sample_details.partial_sample == True:
            data = self.benchmark.get_sampled_labeled_data(
                dataset_name=task_name,
                n_samples=partial_sample_details.n_sample_target,
            )[partial_sample_details.selected_target_idx]
        else:
            data = self.benchmark.get_data(task_name)
        X_train, y_train = data["X_train"], data["y_train"]
        weights = np.ones(X_train.shape[0]) / X_train.shape[0]
        data_bundle = DataBundle(X_train, y_train, weights)
        return data_bundle

    def _get_validation_data_rkme(
        self, task_name: str, partial_sample_details: PartialSampleDetails
    ) -> DataBundle:
        if partial_sample_details.partial_sample == True:
            specs = self.benchmark.get_sampled_data_requirement(
                task_name,
                n_samples=partial_sample_details.n_sample_target,
                use_unlabeled_data=partial_sample_details.target_spec_use_unlabeled_data,
            )
            current_spec = specs[partial_sample_details.selected_target_idx]
        else:
            current_spec = self.benchmark.get_full_data_requirement(
                task_name,
                use_unlabeled_data=partial_sample_details.target_spec_use_unlabeled_data,
            )
        data_bundle = DataBundle(
            current_spec.get_z(), current_spec.get_y(), current_spec.get_beta()
        )
        return data_bundle


class TestDataBundleManager(unittest.TestCase):

    def setUp(self):
        from ..utils import get_learnware_and_user_list

        self.learnware_task_name_list, self.user_task_name_list = (
            get_learnware_and_user_list(n_classes=2)
        )

        self.data_bundle_manager = DataBundleManager()

    def test_get_validation_data(self):
        data_type_list = ["raw", "rkme"]
        partial_sample_details_list = [
            PartialSampleDetails(
                partial_sample=True, n_sample_target=100, selected_target_idx=0
            ),
            PartialSampleDetails(partial_sample=False),
        ]
        for data_type in tqdm(data_type_list, desc=""):
            for partial_sample_details in tqdm(
                partial_sample_details_list,
                desc=f"{data_type}",
                leave=False,
            ):
                data_bundle = self.data_bundle_manager.get_validation_data(
                    self.user_task_name_list[0], partial_sample_details, data_type
                )
                print(
                    f": {data_type}, : {partial_sample_details}, : {data_bundle}"
                )

    def test_get_test_data(self):
        data_bundle = self.data_bundle_manager.get_test_data(
            self.user_task_name_list[0]
        )
        print(data_bundle)


# python -m General_hetero_learnware_main.workflow.top_layer.utils
if __name__ == "__main__":
    suite = unittest.TestSuite()
    # suite.addTest(TestDataBundleManager("test_get_validation_data"))
    suite.addTest(TestDataBundleManager("test_get_test_data"))
    unittest.TextTestRunner().run(suite)
