import os
import re
import json
import gzip
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from typing import Union, List

from .utils import get_datasets_meta_data
from .config import DATASET_DIR, META_DATA_DIR
import unittest


class TabularDataset(object):
    def __init__(
        self,
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        cat_idx: list,
        target_type: str,
        num_classes: int,
        num_features: Optional[int] = None,
        num_instances: Optional[int] = None,
        cat_dims: Optional[list] = None,
        split_indeces: Optional[list] = None,
        split_source: Optional[str] = None,
    ) -> None:
        """
        name: name of the dataset
        X: matrix of shape (num_instances x num_features)
        y: array of length (num_instances)
        cat_idx: indices of categorical features
        target_type: {"regression", "classification", "binary"}
        num_classes: 1 for regression 2 for binary, and >2 for classification
        num_features: number of features
        num_instances: number of instances
        split_indeces: specifies dataset splits as a list of dictionaries, with entries "train", "val", and "test".
            each entry specifies the indeces corresponding to the train, validation, and test set.

        ref: https://github.com/naszilla/tabzilla/blob/main/TabZilla/tabzilla_datasets.py
        """
        assert isinstance(X, np.ndarray), "X must be an instance of np.ndarray"
        assert isinstance(y, np.ndarray), "y must be an instance of np.ndarray"
        assert (
            X.shape[0] == y.shape[0]
        ), "X and y must match along their 0-th dimensions"
        assert len(X.shape) == 2, "X must be 2-dimensional"
        assert len(y.shape) == 1, "y must be 1-dimensional"

        if num_instances is not None:
            assert (
                X.shape[0] == num_instances
            ), f"first dimension of X must be equal to num_instances. X has shape {X.shape}"
            assert y.shape == (
                num_instances,
            ), f"shape of y must be (num_instances, ). y has shape {y.shape} and num_instances={num_instances}"
        else:
            num_instances = X.shape[0]

        if num_features is not None:
            assert (
                X.shape[1] == num_features
            ), f"second dimension of X must be equal to num_features. X has shape {X.shape}"
        else:
            num_features = X.shape[1]

        if len(cat_idx) > 0:
            assert (
                max(cat_idx) <= num_features - 1
            ), f"max index in cat_idx is {max(cat_idx)}, but num_features is {num_features}"
        assert target_type in ["regression", "classification", "binary"]

        if target_type == "regression":
            assert num_classes == 1
        elif target_type == "binary":
            assert num_classes == 1
        elif target_type == "classification":
            assert num_classes > 2

        self.name = name
        self.X = X
        self.y = y
        self.cat_idx = cat_idx
        self.target_type = target_type
        self.num_classes = num_classes
        self.num_features = num_features
        self.cat_dims = cat_dims
        self.num_instances = num_instances
        self.split_indeces = split_indeces
        self.split_source = split_source

        pass

    def target_encode(self):
        # print("target_encode...")
        le = LabelEncoder()
        self.y = le.fit_transform(self.y)

        # Sanity check
        if self.target_type == "classification":
            assert self.num_classes == len(
                le.classes_
            ), "num_classes was set incorrectly."

    def cat_feature_encode(self):
        # print("cat_feature_encode...")
        if not self.cat_dims is None:
            raise RuntimeError(
                "cat_dims is already set. Categorical feature encoding might be running twice."
            )
        self.cat_dims = []

        # Preprocess data
        for i in range(self.num_features):
            if self.cat_idx and i in self.cat_idx:
                le = LabelEncoder()
                self.X[:, i] = le.fit_transform(self.X[:, i])

                # Setting this?
                self.cat_dims.append(len(le.classes_))

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "cat_idx": self.cat_idx,
            "cat_dims": self.cat_dims,
            "target_type": self.target_type,
            "num_classes": self.num_classes,
            "num_features": self.num_features,
            "num_instances": self.num_instances,
            "split_source": self.split_source,
        }

    @classmethod
    def read(cls, p: Path):
        """read a dataset from a folder"""

        # make sure that all required files exist in the directory
        X_path = p.joinpath("X.npy.gz")
        y_path = p.joinpath("y.npy.gz")
        metadata_path = p.joinpath("metadata.json")
        split_indeces_path = p / "split_indeces.npy.gz"

        assert X_path.exists(), f"path to X does not exist: {X_path}"
        assert y_path.exists(), f"path to y does not exist: {y_path}"
        assert (
            metadata_path.exists()
        ), f"path to metadata does not exist: {metadata_path}"
        assert (
            split_indeces_path.exists()
        ), f"path to split indeces does not exist: {split_indeces_path}"

        # read data
        with gzip.GzipFile(X_path, "r") as f:
            X = np.load(f, allow_pickle=True)
        with gzip.GzipFile(y_path, "r") as f:
            y = np.load(f)
        with gzip.GzipFile(split_indeces_path, "rb") as f:
            split_indeces = np.load(f, allow_pickle=True)

        # read metadata
        with open(metadata_path, "r") as f:
            kwargs = json.load(f)

        kwargs["X"], kwargs["y"], kwargs["split_indeces"] = X, y, split_indeces
        return cls(**kwargs)

    def write(self, p: Path, overwrite=False) -> None:
        """write the dataset to a new folder. this folder cannot already exist"""

        if not overwrite:
            assert ~p.exists(), f"the path {p} already exists."

        # create the folder
        p.mkdir(parents=True, exist_ok=overwrite)

        # write data
        with gzip.GzipFile(p.joinpath("X.npy.gz"), "w") as f:
            np.save(f, self.X)
        with gzip.GzipFile(p.joinpath("y.npy.gz"), "w") as f:
            np.save(f, self.y)
        with gzip.GzipFile(p.joinpath("split_indeces.npy.gz"), "wb") as f:
            np.save(f, self.split_indeces)

        # write metadata
        with open(p.joinpath("metadata.json"), "w") as f:
            metadata = self.get_metadata()
            json.dump(self.get_metadata(), f, indent=4)


class TabzillaLoader:
    def __init__(self, regenerate_meta_info=False):
        self.datasets_path = DATASET_DIR
        self.metadata_df = get_datasets_meta_data(
            DATASET_DIR,
            META_DATA_DIR,
            regenerate_meta_info,
        )

    def get_metadata(
        self, dataset_name: Union[str, List[str]], res_file_path: Optional[str] = None
    ) -> List[dict]:
        """
        Retrieve metadata for a given dataset or list of datasets.

        Parameters
        ----------
        dataset_name : str or List[str]
            The name of the dataset to retrieve metadata for, or a list of dataset names.
        res_file_path : str, optional
            The path to save the metadata to a csv file.

        Returns
        -------
        List[dict]
            A list of dictionaries where each dictionary contains metadata of a dataset.

        Raises
        ------
        ValueError
            If `dataset_name` is not a string or list of strings, or if any specified dataset
            cannot be found in the metadata.
        """
        if isinstance(dataset_name, str):
            # Handle a single dataset name
            if dataset_name not in self.get_dataset_list():
                raise ValueError(f"Dataset {dataset_name} not found.")
            result = self.metadata_df.loc[self.metadata_df["name"] == dataset_name]
        elif isinstance(dataset_name, list):
            # Handle a list of dataset names
            for name in dataset_name:
                if name not in self.get_dataset_list():
                    raise ValueError(f"Dataset {name} not found.")
            result = self.metadata_df[self.metadata_df["name"].isin(dataset_name)]
        else:
            raise ValueError(
                "Input must be a dataset name (str) or a list of names (List[str])."
            )

        if result.empty:
            meta_info = []  # Or return None or raise an exception, as needed
        else:
            meta_info = result.to_dict(orient="records")

        if res_file_path is not None:
            df_meta_info = pd.DataFrame(meta_info)
            df_meta_info.to_csv(res_file_path)

        return meta_info

    def get_all_metadata(self):
        return self.metadata_df

    def get_dataset_list(self, task_type=None):
        if task_type is not None:
            return self.metadata_df[self.metadata_df["task_type"] == task_type][
                "name"
            ].tolist()
        return self.metadata_df["name"].tolist()

    def get_task_type(self, dataset_name: str):
        return self.metadata_df[self.metadata_df["name"] == dataset_name][
            "task_type"
        ].values[0]

    def get_dataset(self, dataset_name: str) -> TabularDataset:
        return TabularDataset.read(Path(os.path.join(self.datasets_path, dataset_name)))

    def get_standard_dataset(self, dataset_name: str):
        dataset = self.get_dataset(dataset_name)
        X, y, split_indeces = dataset.X, dataset.y, dataset.split_indeces
        task_type = self.get_task_type(dataset_name)
        return {
            "task_name": dataset_name,
            "X": X.astype(np.float32),
            "y": y.astype(np.float32),
            "split_indeces": split_indeces,
            "task_type": task_type,
        }

    def get_cat_feature_info(self, dataset_name: str):
        meta_data = self.get_metadata(dataset_name)
        cat_idx = meta_data["cat_idx"]
        cat_dims = meta_data["cat_dims"]
        cat_feature_info = {"cat_idx": cat_idx, "cat_dims": cat_dims}
        return cat_feature_info

    def get_split_dataset(self, dataset_name: str):
        """
        Retrieves a split dataset for a specified task and normalizes the target variable for regression.

        This method extracts a dataset by its name, retrieves the corresponding splits for training,
        validation, and testing, and prepares the data accordingly. If the task type is regression,
        it additionally performs min-max normalization on the target variable `y`, scaling it to the
        range [0, 1].

        Parameters
        ----------
        dataset_name : str
            The name of the dataset to retrieve. This name is used to fetch the dataset details,
            including feature matrices `X`, target variables `y`, and indices for data splitting.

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

        Notes
        -----
        - The target variable `y` is only normalized for regression tasks; for classification tasks,
          it is used as provided.
        - The validation and test indices are merged to form the test set in this setup.
        """
        dataset_info = self.get_standard_dataset(dataset_name)
        X, y, split_indeces, task_type = (
            dataset_info["X"],
            dataset_info["y"],
            dataset_info["split_indeces"],
            dataset_info["task_type"],
        )
        train_split = split_indeces[0]["train"]
        val_split = split_indeces[0]["val"]
        test_split = split_indeces[0]["test"]
        X_train, X_val, X_test = X[train_split], X[val_split], X[test_split]
        y_train, y_val, y_test = y[train_split], y[val_split], y[test_split]
        if task_type == "regression":
            # use min max scaler for regression y
            y_scaler = MinMaxScaler()
            y_scaler.fit(y_train.reshape(-1, 1))
            y_train = y_scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
            y_val = y_scaler.transform(y_val.reshape(-1, 1)).reshape(-1)
            y_test = y_scaler.transform(y_test.reshape(-1, 1)).reshape(-1)
        return {
            "task_name": dataset_name,
            "task_type": task_type,  # "classification" or "regression
            "X": X,
            "y": y,
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "X_train_whole": np.concatenate([X_train, X_val], axis=0),
            "y_train_whole": np.concatenate([y_train, y_val], axis=0),
        }

    @classmethod
    def extract_dataset_name(cls, dataset_name: str):
        pattern = r"openml__(.*)__"
        match = re.search(pattern, dataset_name)
        extracted_dataset_name = match.group(1)
        return extracted_dataset_name


class TestTabzillaLoader(unittest.TestCase):
    def setUp(self):
        self.loader = TabzillaLoader()

    def test_get_dataset_list(self):
        dataset_list = self.loader.get_dataset_list()
        print(dataset_list)
        print(len(dataset_list))

    def test_get_split_dataset(self):
        for dataset_name in self.loader.get_dataset_list():
            dataset = self.loader.get_split_dataset(dataset_name)
            print("----------------------------------------")
            print(f"Task name: {dataset['task_name']}")
            print(f"Task type: {dataset['task_type']}")
            print(f"Feature matrix X shape: {dataset['X'].shape}")
            print(f"Label vector y shape: {dataset['y'].shape}")
            print(f"Training set features X_train shape: {dataset['X_train'].shape}")
            print(f"Training set labels y_train shape: {dataset['y_train'].shape}")
            print(f"Validation set features X_val shape: {dataset['X_val'].shape}")
            print(f"Validation set labels y_val shape: {dataset['y_val'].shape}")
            print(f"Test set features X_test shape: {dataset['X_test'].shape}")
            print(f"Test set labels y_test shape: {dataset['y_test'].shape}")
            print(
                f"Complete training set features X_train_whole shape: {dataset['X_train_whole'].shape}"
            )
            print(
                f"Complete training set labels y_train_whole shape: {dataset['y_train_whole'].shape}"
            )
            print("----------------------------------------\n")


# python -m General_hetero_learnware_main.benchmarks.datasets_source.tabzilla.tabzilla_loader
if __name__ == "__main__":
    suite = unittest.TestSuite()
    suite.addTest(TestTabzillaLoader("test_get_dataset_list"))
    # suite.addTest(TestTabzillaLoader("test_get_split_dataset"))
    unittest.TextTestRunner().run(suite)
