import os
import numpy as np
import pandas as pd
from loguru import logger
import pickle
from scipy import stats
import joblib
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.model_selection import train_test_split
from typing import List
from ..baselines.self_training.lgbm import train_lgb_model
from ..core.specification import LabeledSpecificationCLS

from .config import CACHE_DIR
from .utils import sample_labeled_data, MultiClassDatasetProcessor
from learnware.specification import RKMETableSpecification
import json
from datetime import datetime
import unittest


class LearnwareBenchmark:
    DATA_LOADER_NAME_LIST = ["tabzilla", "talent"]

    def __init__(
        self,
        dataloader_name="tabzilla",
        preprocess_type="StandardScaler",
        cuda_idx=0,
    ):
        """_summary_

        Parameters
        ----------
        preprocess_type : str, optional, default="StandardScaler"
            The type of preprocessing to apply to the dataset. Supported types are:
            - "None": No preprocessing is applied.
            - "StandardScaler": Standardize features by removing the mean and scaling to unit variance.
            - "MaxAbsScaler": Scale each feature by its maximum absolute value.
        """
        if dataloader_name not in self.DATA_LOADER_NAME_LIST:
            raise ValueError(
                f"Invalid dataloader name: {dataloader_name}, must be in {self.DATA_LOADER_NAME_LIST}"
            )
        if dataloader_name == "tabzilla":
            from .datasets_source.tabzilla import TabzillaLoader

            self.dataset_loader = TabzillaLoader()
        elif dataloader_name == "talent":
            from .datasets_source.talent import TalentDataLoader

            self.dataset_loader = TalentDataLoader()
        self.dataloader_name = dataloader_name
        self.preprocess_type = preprocess_type

        self._initialize_dir()

        self.dataset_list = self.dataset_loader.get_dataset_list()

        self.cuda_idx = cuda_idx
        self.spec_coef = 10

        self.multiclass_processor = MultiClassDatasetProcessor(dataloader_name)

    def _initialize_dir(self):
        current_dataloader_dir = os.path.join(CACHE_DIR, self.dataloader_name)
        os.makedirs(current_dataloader_dir, exist_ok=True)
        self.current_dataloader_dir = current_dataloader_dir

        current_dataset_dir = os.path.join(current_dataloader_dir, "datasets")
        current_model_dir = os.path.join(current_dataloader_dir, "models")
        current_spec_dir = os.path.join(current_dataloader_dir, "specifications")
        current_requirements_dir = os.path.join(current_dataloader_dir, "requirements")
        for dir in [
            current_dataset_dir,
            current_model_dir,
            current_spec_dir,
            current_requirements_dir,
        ]:
            os.makedirs(dir, exist_ok=True)
        self.full_data_dir = os.path.join(current_dataset_dir, "full")
        self.sampled_data_dir = os.path.join(current_dataset_dir, "sampled")

        self.model_dir = current_model_dir

        self.labeled_rkme_spec_dir = os.path.join(current_spec_dir, "labeled_rkme")
        self.rkme_spec_dir = os.path.join(current_spec_dir, "rkme")
        self.full_requirement_dir = os.path.join(current_requirements_dir, "full")
        self.sampled_requirement_dir = os.path.join(current_requirements_dir, "sampled")
        for dir in [
            self.full_data_dir,
            self.sampled_data_dir,
            self.full_requirement_dir,
            self.sampled_requirement_dir,
            self.labeled_rkme_spec_dir,
            self.rkme_spec_dir,
        ]:
            os.makedirs(dir, exist_ok=True)

    def get_dataset_list(self):
        return self.dataset_list

    def get_n_classes(self, dataset_name):
        return self.dataset_loader.get_metadata(dataset_name)[0]["num_classes"]

    def get_data(self, dataset_name, regenerate=False):
        """
        Retrieve and preprocess the dataset.

        Parameters
        ----------
        dataset_name : str
            The name of the dataset to be retrieved.
        preprocess_type : str, optional
            The type of preprocessing to apply to the dataset. Supported types are:
            - "None": No preprocessing is applied.
            - "StandardScaler": Standardize features by removing the mean and scaling to unit variance.
            - "MaxAbsScaler": Scale each feature by its maximum absolute value.

        Returns
        -------
        dict
            A dictionary containing detailed structured data related to the task, including:
            - "task_name" : str
                The name of the dataset.
            - "task_type" : str
                The type of machine learning task, either "classification" or "regression".
            - "X" : numpy.ndarray
                The full feature matrix for the dataset.
            - "y" : numpy.ndarray
                The full target variable array, min-max normalized for regression tasks.
            - "X_train" : numpy.ndarray
                The training subset of the feature matrix.
            - "X_val" : numpy.ndarray
                The validation subset of the feature matrix.
            - "X_test" : numpy.ndarray
                The test subset of the feature matrix.
            - "y_train" : numpy.ndarray
                The training subset of the target variable, normalized if the task is regression.
            - "y_val" : numpy.ndarray
                The validation subset of the target variable, normalized if the task is regression.
            - "y_test" : numpy.ndarray
                The test subset of the target variable, normalized if the task is regression.
            - "X_train_whole" : numpy.ndarray
                The combined training and validation feature matrix.
            - "y_train_whole" : numpy.ndarray
                The combined training and validation target variable.
        """
        dataset_info_path = os.path.join(
            self.full_data_dir, f"{dataset_name}_{self.preprocess_type}.pkl"
        )
        if os.path.exists(dataset_info_path) and not regenerate:
            with open(dataset_info_path, "rb") as file:
                dataset_info = pickle.load(file)
        else:
            if self.dataloader_name == "tabzilla":
                dataset_info = self.dataset_loader.get_split_dataset(dataset_name)
                if self.preprocess_type == "StandardScaler":
                    scaler = StandardScaler()
                    dataset_info["X_train"] = scaler.fit_transform(
                        dataset_info["X_train"]
                    )
                    dataset_info["X_val"] = scaler.transform(dataset_info["X_val"])
                    dataset_info["X_test"] = scaler.transform(dataset_info["X_test"])
                elif self.preprocess_type == "MaxAbsScaler":
                    scaler = MaxAbsScaler()
                    dataset_info["X_train"] = scaler.fit_transform(
                        dataset_info["X_train"]
                    )
                    dataset_info["X_test"] = scaler.transform(dataset_info["X_test"])
                    dataset_info["X"] = scaler.transform(dataset_info["X"])
                dataset_info["X_train"] = self.fill_nan(
                    dataset_info["X_train"], method="mean"
                )
                means = np.mean(dataset_info["X_train"], axis=0)
                dataset_info["X_val"] = self.fill_nan(
                    dataset_info["X_val"], method="mean", ref_mean=means
                )
                dataset_info["X_test"] = self.fill_nan(
                    dataset_info["X_test"], method="mean", ref_mean=means
                )
                dataset_info["X_train_whole"] = np.concatenate(
                    (dataset_info["X_train"], dataset_info["X_val"]), axis=0
                )
                dataset_info["y_train_whole"] = np.concatenate(
                    (dataset_info["y_train"], dataset_info["y_val"]), axis=0
                )
                dataset_info["X"] = np.concatenate(
                    (
                        dataset_info["X_train"],
                        dataset_info["X_val"],
                        dataset_info["X_test"],
                    ),
                    axis=0,
                )
            elif self.dataloader_name == "talent":
                dataset_info = self.dataset_loader.get_preprocessed_dataset(
                    dataset_name
                )
                
            self.multiclass_processor._process_dataset(dataset_name)
            dataset_info = self.multiclass_processor.transform_data(dataset_info)
            
            with open(dataset_info_path, "wb") as file:
                pickle.dump(dataset_info, file)
     
        return dataset_info

    def get_specification(
        self, dataset_name, model_mode="original", regenerate=False
    ):  # config the randomness
        spec_dir = os.path.join(self.labeled_rkme_spec_dir, model_mode)
        os.makedirs(spec_dir, exist_ok=True)

        spec_path = os.path.join(spec_dir, f"{dataset_name}.json")

        specification = LabeledSpecificationCLS(
            cuda_idx=self.cuda_idx, weights_conditioned=self.spec_coef
        )

        if os.path.exists(spec_path) and not regenerate:
            specification.load(spec_path)
        else:
            dataset_info = self.get_data(dataset_name)
            X_train, y_train = (
                dataset_info["X_train_whole"],
                dataset_info["y_train_whole"],
            )
            model = self.get_model(dataset_name, model_mode)
            y_pre = model.predict(X_train)
            specification.generate_stat_spec_from_data(
                X=X_train, y=y_pre, K=self.get_spec_size(len(y_train))
            )
            specification.save(spec_path)

        return specification

    def get_RKME_specification(self, dataset_name, regenerate=False):
        spec_path = os.path.join(self.rkme_spec_dir, f"{dataset_name}.json")

        specification = RKMETableSpecification(cuda_idx=self.cuda_idx)

        if os.path.exists(spec_path) and not regenerate:
            specification.load(spec_path)
        else:
            dataset_info = self.get_data(dataset_name)
            X_train, y_train = (
                dataset_info["X_train_whole"],
                dataset_info["y_train_whole"],
            )
            specification.generate_stat_spec_from_data(
                X=X_train, K=self.get_spec_size(len(y_train))
            )
            specification.save(spec_path)

        return specification
    
    def get_RKME_requirement_full_data(self, dataset_name, regenerate=False):
        spec_path = os.path.join(self.rkme_spec_dir, f"full_data/{dataset_name}.json")

        specification = RKMETableSpecification(cuda_idx=self.cuda_idx)

        if os.path.exists(spec_path) and not regenerate:
            specification.load(spec_path)
        else:
            dataset_info = self.get_data(dataset_name)
            X_train, y_train = (
                dataset_info["X_train_whole"],
                dataset_info["y_train_whole"],
            )
            X_test, y_test = (
                dataset_info["X_test"],
                dataset_info["y_test"],
            )
            X_whole = np.concatenate((X_train, X_test), axis=0)
            y_whole = np.concatenate((y_train, y_test), axis=0)
            specification.generate_stat_spec_from_data(
                X=X_whole, K=self.get_spec_size(len(y_whole))
            )
            os.makedirs(os.path.dirname(spec_path), exist_ok=True)
            specification.save(spec_path)

        return specification

    def get_RKME_requirement_partial_data(self, dataset_name, n_samples=100, regenerate=False):
        specification_list = []
        for i in range(5):
            spec_path = os.path.join(self.rkme_spec_dir, f"partial_data/{dataset_name}/random={i}.json")
            specification = RKMETableSpecification(cuda_idx=self.cuda_idx)
            if os.path.exists(spec_path) and not regenerate:
                specification.load(spec_path)
            else:
                sampled_labeled_data = self.get_sampled_labeled_data(
                    dataset_name, n_samples=n_samples, regenerate=regenerate
                )
                X_train = sampled_labeled_data[i]["X_train"] 
                y_train = sampled_labeled_data[i]["y_train"]
                dataset_info = self.get_data(dataset_name)
                X_test, y_test = (
                    dataset_info["X_test"],
                    dataset_info["y_test"],
                )
                X_whole = np.concatenate((X_train, X_test), axis=0)
                y_whole = np.concatenate((y_train, y_test), axis=0)
                specification.generate_stat_spec_from_data(
                    X=X_whole, K=self.get_spec_size(len(y_whole))
                )
                os.makedirs(os.path.dirname(spec_path), exist_ok=True)
                specification.save(spec_path)
            specification_list.append(specification)

        return specification_list


    @staticmethod
    def get_spec_size(n_sample):
        if n_sample < 1000:
            return 50
        elif n_sample < 10000:
            return 100
        elif n_sample < 100000:
            return 500
        else:
            return 1000

    def get_metadata(self, dataset_name):
        """
        Retrieve metadata for a given dataset.

        Parameters
        ----------
        dataset_name : str
            The name of the dataset for which to retrieve metadata.

        Returns
        -------
        dict
            A dictionary containing the following keys:
            - name : str
                The name of the dataset.
            - target_type : str
                The type of target variable (e.g., 'classification', 'regression').
            - num_classes : int
                The number of classes in the dataset (if applicable).
            - num_features : int
                The number of features in the dataset.
            - num_instances : int
                The number of instances in the dataset.
            - split_source : str
                The source of the data split.
            - cat_idx : list of int
                Indices of categorical features.
            - cat_dims : list of int
                Dimensions of categorical features.
            - task_type : str
                The type of task (e.g., 'classification', 'regression').
        """
        return self.dataset_loader.get_metadata(dataset_name)[0]

    def get_all_metadata(self):
        return self.dataset_loader.get_all_metadata()

    def get_model(self, dataset_name, mode="original", random_seed=0, regenerate=False):
        current_model_dir = os.path.join(self.model_dir, mode)
        os.makedirs(current_model_dir, exist_ok=True)
        full_data_model_dir = os.path.join(current_model_dir, "full")
        os.makedirs(full_data_model_dir, exist_ok=True)
        if mode == "tuned":
            model_path = os.path.join(
                full_data_model_dir, f"{dataset_name}_{random_seed}.pkl"
            )
        else:
            model_path = os.path.join(full_data_model_dir, f"{dataset_name}.pkl")

        if os.path.exists(model_path) and not regenerate:
            model = joblib.load(model_path)
        else:
            dataset_info = self.get_data(dataset_name)
            task_type = dataset_info["task_type"]
            model = train_lgb_model(
                X_train=dataset_info["X_train"],
                y_train=dataset_info["y_train"],
                X_val=dataset_info["X_val"],
                y_val=dataset_info["y_val"],
                task_type=task_type,
                mode=mode,
                save_path=model_path,
                regenerate=regenerate,
                random_seed=random_seed,
            )
        return model

    def get_model_partial_sample(
        self,
        dataset_name,
        mode="original",
        selected_idx=0,
        n_samples=100,
        regenerate=False,
    ):
        current_model_dir = os.path.join(self.model_dir, mode)
        os.makedirs(current_model_dir, exist_ok=True)
        sampled_data_model_dir = os.path.join(current_model_dir, "sampled")
        os.makedirs(sampled_data_model_dir, exist_ok=True)
        current_dataset_dir = os.path.join(sampled_data_model_dir, dataset_name)
        os.makedirs(current_dataset_dir, exist_ok=True)
        if self.preprocess_type is not None:
            model_path = os.path.join(
                current_dataset_dir,
                f"{dataset_name}_{self.preprocess_type}_{n_samples}_{selected_idx}.pkl",
            )
        else:
            model_path = os.path.join(
                current_dataset_dir,
                f"{dataset_name}_{n_samples}_{selected_idx}.pkl",
            )

        if os.path.exists(model_path) and not regenerate:
            logger.info(f"Load model from {model_path}")
            model = joblib.load(model_path)
        else:
            sampled_labeled_data = self.get_sampled_labeled_data(
                dataset_name, n_samples=n_samples
            )
            current_sampled_data = sampled_labeled_data[selected_idx]
            X_train, y_train = (
                current_sampled_data["X_train"],
                current_sampled_data["y_train"],
            )
            if self.dataloader_name == "talent":

                labels, counts = np.unique(y_train, return_counts=True)
                single_sample_labels = labels[counts == 1]

                if len(single_sample_labels) > 0:
                    for label in single_sample_labels:
                        most_common_label = labels[np.argmax(counts)]
                        most_common_indices = np.where(y_train == most_common_label)[0]
                        random_idx = np.random.choice(most_common_indices)
                        y_train[random_idx] = label

                X_train_train, X_train_val, y_train_train, y_train_val = train_test_split(
                    X_train,
                    y_train,
                    test_size=0.33,
                    random_state=selected_idx,
                    shuffle=True,
                    stratify=y_train,
                )
            else:
                if n_samples < 100:

                    labels, counts = np.unique(y_train, return_counts=True)

                    if len(labels) == 1:

                        flip_indices = np.random.choice(np.where(y_train == labels[0])[0], size=2, replace=False)
                        y_train[flip_indices] = 1 - y_train[flip_indices]  
                    
                    else:
                        single_sample_labels = labels[counts == 1]
                        if len(single_sample_labels) > 0:
                            for label in single_sample_labels:
                                most_common_label = labels[np.argmax(counts)]
                                most_common_indices = np.where(y_train == most_common_label)[0]
                                random_idx = np.random.choice(most_common_indices)
                                y_train[random_idx] = label
                    
                    
                    # print(X_train,y_train)
                    X_train_train, X_train_val, y_train_train, y_train_val = train_test_split(
                        X_train,
                        y_train,
                        test_size=0.33,
                        random_state=selected_idx,
                        shuffle=True,
                        stratify=y_train,
                    )
                    # print(X_train_train,y_train_train)
                    # print(X_train_val,y_train_val)
                else:
                    X_train_train, X_train_val, y_train_train, y_train_val = train_test_split(
                        X_train,
                        y_train,
                        test_size=0.33,
                        random_state=selected_idx,
                        shuffle=True,
                    )


            os.makedirs(current_model_dir, exist_ok=True)

            model = train_lgb_model(
                X_train=X_train_train,
                y_train=y_train_train,
                X_val=X_train_val,
                y_val=y_train_val,
                task_type="classification",
                mode=mode,
                save_path=model_path,
                regenerate=regenerate,
            )
        return model

    @staticmethod
    def fill_nan(data, method="mean", fill_value=0, ref_mean: List[float] = None):
        """
        Fills NaN values in a 2D NumPy array. If any column is entirely NaN, an exception is raised early.

        Parameters:
            data (np.array): The 2D array to be processed.
            method (str): The fill method. 'fixed' uses a fixed value, 'mean' uses the column mean,
                        'median' uses the column median, 'mode' uses the column mode.
            fill_value (int, float): The fill value to use when method='fixed'.

        Returns:
            np.array: The array with NaN values filled.

        Raises:
            ValueError: If any column is entirely NaN.
        """
        for col in range(data.shape[1]):
            if np.isnan(data[:, col]).all():
                if ref_mean is not None and col < len(ref_mean):
                    filled_data = np.copy(data)
                    filled_data[:, col] = ref_mean[col]
                else:
                    raise ValueError(
                        f" {col} NaNref_mean"
                    )

        filled_data = np.copy(data)

        if method == "fixed":
            filled_data = np.nan_to_num(filled_data, nan=fill_value)
        elif method in ["mean", "median", "mode"]:
            for col in range(data.shape[1]):  # Iterate over each column
                if method == "mean":
                    replace_value = np.nanmean(data[:, col])
                elif method == "median":
                    replace_value = np.nanmedian(data[:, col])
                elif method == "mode":
                    replace_value, _ = stats.mode(data[:, col], nan_policy="omit")
                    replace_value = (
                        replace_value[0] if replace_value.size > 0 else np.nan
                    )  # Handle cases where the column is empty or entirely NaN

                mask = np.isnan(data[:, col])
                filled_data[mask, col] = replace_value

        return filled_data

    def get_sampled_labeled_data(self, dataset_name, n_samples=100, regenerate=False):
        pkl_file = f"{n_samples}_{self.preprocess_type}.pkl"
        curr_dir = os.path.join(self.sampled_data_dir, dataset_name)
        os.makedirs(curr_dir, exist_ok=True)
        file_path = os.path.join(curr_dir, pkl_file)

        if os.path.exists(file_path) and not regenerate:
            with open(file_path, "rb") as file:
                sampled_labeled_data = pickle.load(file)
        else:
            sampled_labeled_data = []
            dataset_info = self.get_data(dataset_name)
            X_train, y_train = dataset_info["X_train"], dataset_info["y_train"]
            task_type = dataset_info["task_type"]
            for i in range(5):
                sampled_labeled_data.append(
                    sample_labeled_data(
                        task_type, X_train, y_train, n_samples=n_samples, random_state=i
                    )
                )

            with open(file_path, "wb") as file:
                pickle.dump(sampled_labeled_data, file)

        return sampled_labeled_data

    def get_sampled_data_requirement(
        self, dataset_name, n_samples=100, use_unlabeled_data=True, regenerate=False
    ):
        json_file = f"{n_samples}_spec (use_unlabeled_data:{use_unlabeled_data}).json"
        curr_dir = os.path.join(self.sampled_requirement_dir, dataset_name)
        os.makedirs(curr_dir, exist_ok=True)
        file_path = os.path.join(curr_dir, json_file)

        if os.path.exists(file_path) and not regenerate:
            with open(file_path, "rb") as file:
                sampled_spec = pickle.load(file)
        else:
            sampled_labeled_data = self.get_sampled_labeled_data(
                dataset_name, n_samples=n_samples, regenerate=regenerate
            )
            sampled_spec = []
            for i in range(5):
                spec = LabeledSpecificationCLS(
                    cuda_idx=self.cuda_idx, weights_conditioned=self.spec_coef
                )
                if not use_unlabeled_data:
                    spec.generate_stat_spec_from_data(
                        X=sampled_labeled_data[i]["X_train"],
                        y=sampled_labeled_data[i]["y_train"],
                        K=self.get_spec_size(n_samples),
                    )
                else:
                    dataset_info = self.get_data(dataset_name)
                    X_test, y_test = dataset_info["X_test"], dataset_info["y_test"]
                    X_labeled = sampled_labeled_data[i]["X_train"]
                    y_labeled = sampled_labeled_data[i]["y_train"]
                    X_unlabel = np.concatenate((X_test, X_labeled), axis=0)
                    spec.generate_stat_spec_from_ssl_data(
                        X_unlabel=X_unlabel,
                        X_label=X_labeled,
                        y_label=y_labeled,
                        K=self.get_spec_size(len(y_labeled) + len(y_test)),
                    )
                sampled_spec.append(spec)

            with open(file_path, "wb") as file:
                pickle.dump(sampled_spec, file)

        return sampled_spec

    def get_full_data_requirement(
        self, dataset_name, use_unlabeled_data=True, regenerate=False
    ):
        file_path = os.path.join(self.full_requirement_dir, f"{dataset_name}.json")

        if os.path.exists(file_path) and not regenerate:
            spec = LabeledSpecificationCLS(
                cuda_idx=self.cuda_idx, weights_conditioned=self.spec_coef
            )
            spec.load(file_path)
        else:
            dataset_info = self.get_data(dataset_name)
            X_train, y_train = (
                dataset_info["X_train_whole"],
                dataset_info["y_train_whole"],
            )

            spec = LabeledSpecificationCLS(
                cuda_idx=self.cuda_idx, weights_conditioned=self.spec_coef
            )
            if not use_unlabeled_data:
                spec.generate_stat_spec_from_data(
                    X=X_train, y=y_train, K=self.get_spec_size(len(y_train))
                )
            else:
                dataset_info = self.get_data(dataset_name)
                X_test, y_test = dataset_info["X_test"], dataset_info["y_test"]
                X_labeled = X_train
                y_labeled = y_train
                X_unlabel = np.concatenate((X_test, X_labeled), axis=0)
                spec.generate_stat_spec_from_ssl_data(
                    X_unlabel=X_unlabel,
                    X_label=X_labeled,
                    y_label=y_labeled,
                    K=self.get_spec_size(len(y_train) + len(y_test)),
                )
                spec.save(file_path)

        return spec

    #######################
    # Generate all caches #
    #######################

    def generate_all_caches(
        self,
        cache_name: str,
        task_name_list: List[str],
        regenerate=False,
        n_repeat=5,
        **kwargs,
    ):
        CACHE_NAME_LIST = [
            "data",
            "partial_data",
            "models",
            "models_partial_samples",
            "specifications",
            "RKME_specifications",
            "full_data_requirements",
            "sampled_data_requirements",
            "RKME_requirments_full_data",
            "RKME_requirments_partial_data",
        ]
        if cache_name not in CACHE_NAME_LIST:
            raise ValueError(
                f"Invalid cache name: {cache_name}, must be in {CACHE_NAME_LIST}"
            )

        for task_name in tqdm(task_name_list):
            if cache_name == "data":
                logger.info(f"Generating data for {task_name}")
                self.get_data(task_name, regenerate=regenerate)
            elif cache_name == "partial_data":
                logger.info(f"Generating partial data for {task_name}")
                self.get_sampled_labeled_data(
                    task_name,
                    n_samples=kwargs.get("n_samples", 100),
                    regenerate=regenerate,
                )
            elif cache_name == "models":
                logger.info(f"Generating models for {task_name}")
                mode=kwargs.get("model_mode", "original")
                # mode = "original"
                for random_seed in range(n_repeat):
                    if mode == "original" or mode == "default":
                        current_regenerate = regenerate if random_seed == 0 else False
                    else:
                        current_regenerate = regenerate
                    self.get_model(
                        task_name,
                        mode=mode,
                        random_seed=random_seed,
                        regenerate=current_regenerate,
                    )
            elif cache_name == "models_partial_samples":
                logger.info(f"Generating partial samples models for {task_name}")
                mode=kwargs.get("model_mode", "original")
                for selected_idx in range(n_repeat):
                    self.get_model_partial_sample(
                        task_name,
                        mode=mode,
                        selected_idx=selected_idx,
                        n_samples=kwargs.get("n_samples", 100),
                        regenerate=regenerate,
                    )
            elif cache_name == "specifications":
                logger.info(f"Generating specifications for {task_name}")
                self.get_specification(
                    task_name,
                    model_mode=kwargs.get("model_mode", "original"),
                    regenerate=regenerate,
                )
            elif cache_name == "RKME_specifications":
                logger.info(f"Generating RKME specifications for {task_name}")
                self.get_RKME_specification(task_name, regenerate=regenerate)
            elif cache_name == "full_data_requirements":
                logger.info(f"Generating full data requirements for {task_name}")
                self.get_full_data_requirement(task_name, regenerate=regenerate)
            elif cache_name == "sampled_data_requirements":
                logger.info(f"Generating sampled data requirements for {task_name}")
                self.get_sampled_data_requirement(task_name, n_samples=kwargs.get("n_samples", 100), regenerate=regenerate)
            elif cache_name == "RKME_requirments_full_data":
                logger.info(f"Generating RKME requirments full data for {task_name}")
                self.get_RKME_requirement_full_data(task_name, regenerate=regenerate)
            elif cache_name == "RKME_requirments_partial_data":
                logger.info(f"Generating RKME requirments partial data for {task_name}")
                self.get_RKME_requirement_partial_data(task_name, n_samples=kwargs.get("n_samples", 100), regenerate=regenerate)

        if regenerate:
            for file in os.listdir(self.current_dataloader_dir):
                if file.endswith(".json"):
                    os.remove(os.path.join(self.current_dataloader_dir, file))

            current_time = datetime.now().strftime("%Y-%m-%d")
            with open(
                os.path.join(self.current_dataloader_dir, f"{current_time}.json"), "w"
            ) as file:
                json.dump(kwargs, file)

    def get_binary_classification_dataset_list(self):
        meta_data = self.get_all_metadata()
        if self.dataloader_name == "talent":
            return meta_data[meta_data["num_classes"] == 2]["name"].tolist()
        elif self.dataloader_name == "tabzilla":
            return meta_data[meta_data["target_type"] == "binary"]["name"].tolist()


class TestLearnwareBenchmark(unittest.TestCase):

    def setUp(self):
        from ..workflow.utils import get_learnware_and_user_list
        from .datasets_source.talent.talent_loader import TalentDataLoader

        learnware_list, user_list = get_learnware_and_user_list()
        full_task_list = learnware_list + user_list
        self.tabzilla_task_list = full_task_list
        self.talent_task_list = (
            TalentDataLoader().get_binary_classification_dataset_list()
        )

    def test_generate_all_data_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="data",
            task_name_list=self.tabzilla_task_list,
            regenerate=True,
        )

    def test_generate_all_models_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        cache_name_list = [
            "models",
            # "models_partial_samples",
        ]
        for cache_name in cache_name_list:
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.tabzilla_task_list,
                regenerate=True,
            )

    def test_generate_all_specifications_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )

        benchmark.generate_all_caches(
            cache_name="specifications",
            task_name_list=self.tabzilla_task_list,
            regenerate=True,
        )

    def test_generate_all_caches_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        cache_name_list = [
            "data",
            "partial_data",
            "models",
            "models_partial_samples",
            "specifications",
            "RKME_specifications",
            "full_data_requirements",
            "sampled_data_requirements",
        ]
        for cache_name in tqdm(cache_name_list):
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.tabzilla_task_list,
                regenerate=True,
            )

    def val_all_caches_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        cache_name_list = [
            # "data",
            # "partial_data",
            # "models",
            # "models_partial_samples",
            # "specifications",
            # "RKME_specifications",
            # "full_data_requirements",
            # "sampled_data_requirements",
        ]
        for cache_name in tqdm(cache_name_list):
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.tabzilla_task_list,
                regenerate=False,
            )

    # talent part
    def test_get_binary_classification_dataset_list(self):
        print(self.talent_task_list)
        i=0
        for task_name in self.talent_task_list:
            print(i,task_name)
            i=i+1
        print(len(self.talent_task_list))
        self.assertEqual(len(self.talent_task_list), 120)

    def test_generate_all_data_for_talent(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="talent",
        )
        cache_name_list = [
            "data",
            "partial_data",
        ]
        for cache_name in cache_name_list:
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.talent_task_list,
                regenerate=True,
            )

    def test_generate_all_models_for_talent(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="talent",
        )
        cache_name_list = [
            # "models",
            "models_partial_samples",
        ]   
        for cache_name in cache_name_list:
            model_mode = "tuned"
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.talent_task_list,
                regenerate=True,
                model_mode=model_mode,
            )   


    def test_generate_all_specifications_for_talent(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="talent",
        )
        cache_name_list = [
            "specifications"
        ]   

        for cache_name in tqdm(cache_name_list):
            model_mode = "default"
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.talent_task_list,
                regenerate=True,
                model_mode=model_mode,
            )


    def test_generate_all_caches_for_talent(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="talent",
        )
        cache_name_list = [
            "data",
            "partial_data",
            "models",
            "models_partial_samples",
            "specifications",
            "RKME_specifications",
            "full_data_requirements",
            "sampled_data_requirements",
        ]
        for cache_name in tqdm(cache_name_list):
            if cache_name in ["models", "models_partial_samples", "specifications"]:
                for model_mode in ["original", "default", "tuned"]:
                    benchmark.generate_all_caches(
                        cache_name=cache_name,
                        task_name_list=self.talent_task_list,
                        regenerate=True,
                        model_mode=model_mode,
                    )
            else:
                benchmark.generate_all_caches(
                    cache_name=cache_name,
                    task_name_list=self.talent_task_list,
                    regenerate=True,
                )

    def view_all_caches_for_talent(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="talent",
        )
        cache_name_list = [
            "data",
            "partial_data",
            "models",
            "models_partial_samples",
            "specifications",
            "RKME_specifications",
            "full_data_requirements",
            "sampled_data_requirements",
        ]
        for cache_name in tqdm(cache_name_list):
            if cache_name in ["models", "models_partial_samples", "specifications"]:
                for model_mode in ["original", "default", "tuned"]:
                    benchmark.generate_all_caches(
                        cache_name=cache_name,
                        task_name_list=self.talent_task_list,
                        regenerate=False,
                        model_mode=model_mode,
                    )
            else:
                benchmark.generate_all_caches(
                    cache_name=cache_name,
                    task_name_list=self.talent_task_list,
                    regenerate=False,
                )

    def test_generate_partial_data_25_50_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        for n_samples in [25, 50]:
            benchmark.generate_all_caches(
                cache_name="partial_data",
                task_name_list=self.tabzilla_task_list,
                regenerate=False,
                n_samples=n_samples,
            )
            benchmark.generate_all_caches(
                cache_name="models_partial_samples",
                task_name_list=self.tabzilla_task_list,
                regenerate=False,
                n_samples=n_samples,
            )
            benchmark.generate_all_caches(
                cache_name="sampled_data_requirements",
                task_name_list=self.tabzilla_task_list,
                regenerate=False,
                n_samples=n_samples,
            )

    def test_generate_RKME_requirement_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        cache_name_list = [
            "RKME_requirments_full_data",
            "RKME_requirments_partial_data"
        ]
        for cache_name in tqdm(cache_name_list):
            benchmark.generate_all_caches(
                cache_name=cache_name,
                task_name_list=self.tabzilla_task_list,
                regenerate=False,
            )  

class TestLearnwareBenchmarkMultiClass(unittest.TestCase):
    def setUp(self):
        from ..workflow.utils.dataset_utils import MultiClassDatasetManager, get_multiclass_list
        manager = MultiClassDatasetManager(dataloader_name="tabzilla")
        # self.dataset_list = manager.get_multi_class_dataset_list(mode="filtered")

        self.dataset_list = get_multiclass_list()
        # self.dataset_list = ["openml__connect-4__146195"]


        logger.info(f"Length of dataset_list: {len(self.dataset_list)}")
        
    def test_genererate_all_data_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="data",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        
    def test_generate_partial_data_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="partial_data",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        
    def test_generate_all_model_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="models",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        
    def test_generate_partial_model_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="models_partial_samples",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        
    def test_generate_all_requirement_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="full_data_requirements",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        
    def test_generate_partial_requirement_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="sampled_data_requirements",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
    
    def test_generate_RKME_for_tabzilla(self):
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        benchmark.generate_all_caches(
            cache_name="specifications",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        benchmark.generate_all_caches(
            cache_name="RKME_specifications",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        benchmark.generate_all_caches(
            cache_name="RKME_requirments_full_data",
            task_name_list=self.dataset_list,
            regenerate=True,
        )
        benchmark.generate_all_caches(
            cache_name="RKME_requirments_partial_data",
            task_name_list=self.dataset_list,
            regenerate=True,
        )

    def test_misc(self):
        from collections import Counter
        benchmark = LearnwareBenchmark(
            dataloader_name="tabzilla",
        )
        data=benchmark.get_data(dataset_name="openml__balance-scale__11")
        print(data.keys())
        y=data["y"]
        print(Counter(y))
        # benchmark.get_full_data_requirement(dataset_name="openml__covertype__7593")

# python -m General_hetero_learnware_main.benchmarks.learnware_benchmark
if __name__ == "__main__":
    suite = unittest.TestSuite()
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_data_for_tabzilla"))
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_models_for_tabzilla"))
    # suite.addTest(
    #     TestLearnwareBenchmark("test_generate_all_specifications_for_tabzilla")
    # )
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_caches_for_tabzilla"))
    # suite.addTest(TestLearnwareBenchmark("val_all_caches_for_tabzilla"))
    # suite.addTest(TestLearnwareBenchmark("test_get_binary_classification_dataset_list"))
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_data_for_talent"))
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_models_for_talent"))
    #suite.addTest(TestLearnwareBenchmark("test_generate_all_specifications_for_talent"))
    # suite.addTest(TestLearnwareBenchmark("test_generate_all_caches_for_talent"))
    # # suite.addTest(TestLearnwareBenchmark("test_generate_partial_data_25_50_for_tabzilla"))
    # suite.addTest(TestLearnwareBenchmark("test_generate_RKME_requirement_for_tabzilla"))
    # suite.addTest(TestLearnwareBenchmark("view_all_caches_for_talent"))

    suite.addTest(TestLearnwareBenchmarkMultiClass("test_genererate_all_data_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_partial_data_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_all_model_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_partial_model_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_all_requirement_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_partial_requirement_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_generate_RKME_for_tabzilla"))
    suite.addTest(TestLearnwareBenchmarkMultiClass("test_misc"))
    unittest.TextTestRunner().run(suite)
