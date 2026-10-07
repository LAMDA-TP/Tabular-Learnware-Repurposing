import numpy as np
import torch.nn as nn
from typing import List, Tuple, Union, Any
from sklearn.metrics import accuracy_score, f1_score
from ...core.specification import LabeledSpecificationCLS
from joblib import Parallel, delayed
from ..core_layer import (
    MappingInfoFetcher,
    PartialSampleDetails,
    get_source_model_prediction,
)
from ...benchmarks import LearnwareBenchmark
from .utils import DataBundle, ModelBundle
from ...baselines import evaluate_loss



class GeneralHeteroLearnwareMarket:

    def __init__(
        self, dataloader_name: str, learnware_task_name_list: List[str], cuda_idx=0
    ):
        self.learnware_task_name_list = learnware_task_name_list
        self.cuda_idx = cuda_idx
        if dataloader_name != "tabzilla":
            raise ValueError(
                f"Invalid dataloader name: {dataloader_name}. Supported dataloaders are: tabzilla"
            )
        self.learnware_benchmark = LearnwareBenchmark(
            dataloader_name=dataloader_name, cuda_idx=cuda_idx
        )  # NOTE: See inline context for this implementation detail.
        self.dataloader_name = dataloader_name
        self.cuda_idx = cuda_idx

    def set_config(
        self,
        source_model_training_strategy: str = "original",
        label_mapping_search_strategy: str = "heuristic",
        generate_cache: bool = True,
        user_dataset_loader_name: str = "tabzilla",
    ):
        self.mapping_info_fetcher = MappingInfoFetcher(
            source_model_training_strategy=source_model_training_strategy,
            label_mapping_search_strategy=label_mapping_search_strategy,
            cuda_idx=self.cuda_idx,
            generate_cache=generate_cache,
            source_dataset_loader_name=self.dataloader_name,
            target_dataset_loader_name=user_dataset_loader_name,
        )
        self.user_benchmark = LearnwareBenchmark(
            dataloader_name=user_dataset_loader_name, cuda_idx=self.cuda_idx
        )

    def recommend(
        self,
        user_task_name: str,
        user_partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        preset_mapping_config_name: str = "market_identification_simple_validation",
        k_top_models: int = 5,
        random_seed: int = 0,  # NOTE: See inline context for this implementation detail.
        regenerate: bool = False,
    ):
        # load all source models, mapping info and task requirement for single user task
        self.mapping_info_fetcher.set_config(
            preset_config_name=preset_mapping_config_name,
            partial_sample_details=user_partial_sample_details,
        )
        source_models, feature_aligned_models, class_mapping_list, task_requirement = (
            self._load_models_and_data(
                user_task_name,
                user_partial_sample_details,
                random_seed=random_seed,
                regenerate=regenerate,
            )
        )

        # select best k models
        best_model_idxes = self._select_best_k_models(
            k=k_top_models,
            source_models=source_models,
            feature_aligned_models=feature_aligned_models,
            class_mapping_list=class_mapping_list,
            task_requirement=task_requirement,
        )
        # create model bundles
        model_bundles = [
            self._create_model_bundle(
                source_models[idx], feature_aligned_models[idx], class_mapping_list[idx], model_name=self.learnware_task_name_list[idx]
            )
            for idx in best_model_idxes
        ]

        refuse = False

        if user_partial_sample_details.partial_sample:
            user_requirement = self.user_benchmark.get_sampled_data_requirement(user_task_name)[user_partial_sample_details.selected_target_idx]
        else:
            user_requirement = self.user_benchmark.get_full_data_requirement(user_task_name)
        

        X, y, weights = (
            user_requirement.get_z(),
            user_requirement.get_y(),
            user_requirement.get_beta(),
        )
        base_model_performance = self._compute_linear_knn_min_performance(
            X=X,
            y=y,
            weights=weights,
            repeat_idx=user_partial_sample_details.selected_target_idx,
            partial_sample=user_partial_sample_details.partial_sample,
        )

        learnware_prediction = []
        for model_bundle in model_bundles:
            predictions = get_source_model_prediction(
                source_model=model_bundle.source_model,
                Xt_test=X,
                align_model=model_bundle.feature_aligned_model,
                task_type="classification",
                class_mapping_arr=model_bundle.class_mapping,
            )
            learnware_prediction.append(predictions)

        
        learnware_prediction = np.mean(learnware_prediction,axis=0)
        learnware_performance = evaluate_loss(
            task_type = "classification",
            y_true = y,
            y_predict = learnware_prediction,
            weight=weights,
        )

        if base_model_performance >= learnware_performance:
            refuse = True
        
        return model_bundles, refuse

    def _compute_linear_knn_min_performance(
        self,
        X,
        y,
        weights,
        repeat_idx: int,
        partial_sample: bool,
    ) -> float:
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.neighbors import KNeighborsClassifier

        random_state = 0 if partial_sample else repeat_idx

        linear_model = LogisticRegressionCV(
            cv=5,
            max_iter=1000,
            random_state=random_state,
            multi_class="auto",
        )
        linear_model.fit(X, y, weights)
        linear_pred = linear_model.predict_proba(X)
        linear_perf = evaluate_loss(
            task_type="classification",
            y_true=y,
            y_predict=linear_pred,
            weight=weights,
        )

        knn_model = KNeighborsClassifier()
        knn_model.fit(X, y)
        knn_pred = knn_model.predict_proba(X)
        knn_perf = evaluate_loss(
            task_type="classification",
            y_true=y,
            y_predict=knn_pred,
            weight=weights,
        )

        return min(linear_perf, knn_perf)

    #######################################################
    # Load all learnware models and user task requirement #
    #######################################################

    def _load_models_and_data(
        self,
        user_task_name,
        user_partial_sample_details: PartialSampleDetails,
        random_seed: int = 0,
        regenerate: bool = False,
    ):
        source_models = self._get_source_models()
        task_requirement = self._get_user_task_requirements(
            user_task_name, user_partial_sample_details
        )

        num_learnware = len(self.learnware_task_name_list)

        def _fetch_mapping_by_index(idx: int):
            learnware_task_name = self.learnware_task_name_list[idx]
            align_model, class_mapping = self.mapping_info_fetcher.fetch_feature_mapping(
                user_task_name=user_task_name,
                learnware_task_name=learnware_task_name,
                random_seed=random_seed,
                regenerate=regenerate,
            )
            return idx, align_model, class_mapping

        # results = Parallel(n_jobs=8, prefer="threads")(
        #     delayed(_fetch_mapping_by_index)(i) for i in range(num_learnware)
        # )

        results = Parallel(n_jobs=8)(
            delayed(_fetch_mapping_by_index)(i) for i in range(num_learnware)
        )
        feature_aligned_models = [None] * num_learnware
        class_mapping_list = [None] * num_learnware
        for idx, align_model, class_mapping in results:
            feature_aligned_models[idx] = align_model
            class_mapping_list[idx] = class_mapping

        return (
            source_models,
            feature_aligned_models,
            class_mapping_list,
            task_requirement,
        )

    def _get_source_models(self):
        source_models = []
        for source_dataset_name in self.learnware_task_name_list:
            source_models.append(self.learnware_benchmark.get_model(source_dataset_name))
        return source_models

    def _get_all_mapping_info_for_single_user_task(
        self, user_task_name: str, random_seed: int, regenerate: bool = False
    ):
        feature_aligned_models = []
        class_mapping_list = []
        for learnware_task_name in self.learnware_task_name_list:
            align_model, class_mapping = (
                self.mapping_info_fetcher.fetch_feature_mapping(
                    user_task_name=user_task_name,
                    learnware_task_name=learnware_task_name,
                    random_seed=random_seed,  # NOTE: See inline context for this implementation detail.
                    regenerate=regenerate,
                )
            )
            feature_aligned_models.append(align_model)
            class_mapping_list.append(class_mapping)
        return feature_aligned_models, class_mapping_list

    def _get_user_task_requirements(
        self,
        user_task_name,
        user_partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    ) -> LabeledSpecificationCLS:
        if user_partial_sample_details.partial_sample == True:
            specs = self.user_benchmark.get_sampled_data_requirement(
                user_task_name,
                n_samples=user_partial_sample_details.n_sample_target,
                use_unlabeled_data=user_partial_sample_details.target_spec_use_unlabeled_data,
            )
            return specs[user_partial_sample_details.selected_target_idx]
        else:
            return self.user_benchmark.get_full_data_requirement(
                user_task_name,
                use_unlabeled_data=user_partial_sample_details.target_spec_use_unlabeled_data,
            )

    ##################
    # Recommendation #
    ##################

    def _select_best_k_models(
        self,
        k,
        source_models,
        feature_aligned_models,
        class_mapping_list,
        task_requirement: LabeledSpecificationCLS,
    ):
        performances = self._get_source_models_performance(
            source_models, feature_aligned_models, class_mapping_list, task_requirement
        )
        best_model_idxes = np.argsort(performances)[::-1][:k]
        return best_model_idxes

    def _get_source_models_performance(
        self,
        source_models,
        feature_aligned_models,
        class_mapping_list,
        task_requirement: LabeledSpecificationCLS,
    ):
        predict_infos = []
        for source_model, feature_aligned_model, class_mapping in zip(
            source_models, feature_aligned_models, class_mapping_list
        ):
            predict_info = self._get_single_source_model_prediction_info(
                source_model, feature_aligned_model, class_mapping, task_requirement
            )
            predict_infos.append(predict_info)
        performances = [
            self._get_single_source_model_performance(predict_info)
            for predict_info in predict_infos
        ]
        return performances

    def _get_single_source_model_prediction_info(
        self,
        source_model,
        feature_aligned_model,
        class_mapping,
        task_requirement: Union[LabeledSpecificationCLS, DataBundle],
    ):
        weights, samples, labels = self._get_data_from_task_requirement(
            task_requirement
        )
        predictions = get_source_model_prediction(
            source_model=source_model,
            Xt_test=samples,
            align_model=feature_aligned_model,
            task_type="classification",
            class_mapping_arr=class_mapping,
        )
        info = {
            "weights": weights,
            "samples": samples,
            "labels": labels,
            "predictions": predictions,
        }
        return info

    def _get_data_from_task_requirement(
        self, task_requirement: Union[LabeledSpecificationCLS, DataBundle]
    ):
        if isinstance(task_requirement, LabeledSpecificationCLS):
            weights = task_requirement.get_beta()
            samples = task_requirement.get_z()
            labels = task_requirement.get_y()
        elif isinstance(task_requirement, DataBundle):
            weights = task_requirement.weights
            samples = task_requirement.X
            labels = task_requirement.y
        return weights, samples, labels

    def _get_single_source_model_performance(
        self,
        predict_info,
        performance_type="accuracy",  # accuracy, f1score
    ):  # NOTE: See inline context for this implementation detail.
        """

        Parameters
        ----------
        predict_info : dict
            
        performance_type : str
            ,'accuracy''recall'

        Returns
        -------
        float
            
        """
        weights = predict_info["weights"]
        labels = predict_info["labels"]
        predictions = predict_info["predictions"]

        pred_labels = np.argmax(predictions, axis=1)

        if performance_type == "accuracy":
            weighted_performance = accuracy_score(
                y_true=labels, y_pred=pred_labels, sample_weight=weights
            )

        elif performance_type == "f1score":
            weighted_performance = f1_score(
                y_true=labels,
                y_pred=pred_labels,
                sample_weight=weights,
                average="macro",
            )

        return weighted_performance

    #########
    # Utils #
    #########

    def _create_model_bundle(
        self,
        source_model: Any,
        feature_aligned_model: nn.Module,
        class_mapping: np.ndarray,
        model_name: str = None,
    ) -> ModelBundle:
        """Create a model bundle used by downstream reuse components."""
        return ModelBundle(
            source_model=source_model,
            feature_aligned_model=feature_aligned_model,
            class_mapping=class_mapping,
            model_name=model_name,
        )

