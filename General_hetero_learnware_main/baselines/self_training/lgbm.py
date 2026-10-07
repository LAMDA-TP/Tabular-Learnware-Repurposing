import joblib
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score, mean_squared_error
import os
import unittest
from ...utils import fix_seed
from .lgb_talent import train_lgb_tuned_model, train_lgb_default_model

def train_lgb_model(
    X_train,
    y_train,
    X_val,
    y_val,
    task_type,
    mode="original",
    save_path=None,
    regenerate=False,
    random_seed=0,
):
    MODE_LIST = ["original", "default", "tuned"]
    if mode not in MODE_LIST:
        raise ValueError(f"mode must be one of {MODE_LIST}, but got {mode}")

    if mode == "original":
        return train_lgb_model_original(
            X_train,
            y_train,
            X_val,
            y_val,
            task_type,
            save_path,
            regenerate,
            random_seed,
        )
    elif mode == "default":
        return train_lgb_default_model(
            X_train,
            y_train,
            X_val,
            y_val,
            task_type,
            save_path,
            regenerate,
            random_seed,
        )
    elif mode == "tuned":
        return train_lgb_tuned_model(
            X_train,
            y_train,
            X_val,
            y_val,
            task_type,
            save_path,
            regenerate,
            random_seed,
        )
    else:
        assert False, f"mode must be one of {MODE_LIST}, but got {mode}"


def train_lgb_model_original(
    X_train,
    y_train,
    X_val,
    y_val,
    task_type,
    save_path=None,
    regenerate=False,
    random_seed=0,
):
    """
    If a model exists at save_path, it is loaded and returned. Otherwise, trains a new LightGBM model.
    """
    # Load model if exists
    if save_path is not None and os.path.exists(save_path) and not regenerate:
        return joblib.load(save_path)

    # Define parameter grid
    lgb_params_list = [
        [0.015, 224, 66],
        [0.005, 300, 50],
        [0.01, 128, 80],
        [0.15, 224, 80],
        [0.01, 300, 66],
    ]

    # Base LightGBM parameters
    lgb_params = {
        "boosting_type": "gbdt",
        "learning_rate": None,
        "num_leaves": None,
        "max_depth": None,
        "n_estimators": 1000,
        "boost_from_average": False,
        "verbose": -1,
    }

    if task_type == "classification":
        classes = np.unique(y_train)
        if len(classes) == 2:
            lgb_params["objective"] = "binary"
            lgb_params["metric"] = "binary_logloss"
        else:
            lgb_params["objective"] = "multiclass"
            lgb_params["metric"] = "multi_logloss"
        model_class = lgb.LGBMClassifier
        evaluate = accuracy_score
    elif task_type == "regression":
        lgb_params["objective"] = "regression"
        lgb_params["metric"] = "rmse"
        model_class = lgb.LGBMRegressor
        evaluate = lambda true, pred: np.sqrt(mean_squared_error(true, pred))  # RMSE
    else:
        raise ValueError("task_type must be 'classification' or 'regression'.")

    # Training and validation
    best_param, best_score = None, None
    for param in lgb_params_list:
        lgb_params["learning_rate"] = param[0]
        lgb_params["num_leaves"] = param[1]
        lgb_params["max_depth"] = param[2]

        model = model_class(**lgb_params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        score = evaluate(y_val, y_pred)
        print(
            f"learning_rate={param[0]}, num_leaves={param[1]}, max_depth={param[2]}, score={score}"
        )

        if (
            best_score is None
            or (task_type == "classification" and score > best_score)
            or (task_type == "regression" and score < best_score)
        ):
            best_param, best_score = param, score

    # Train the final model with the best parameters found
    lgb_params["learning_rate"] = best_param[0]
    lgb_params["num_leaves"] = best_param[1]
    lgb_params["max_depth"] = best_param[2]
    model = model_class(**lgb_params)
    X_train_whole = np.concatenate((X_train, X_val), axis=0)
    y_train_whole = np.concatenate((y_train, y_val), axis=0)
    model.fit(X_train_whole, y_train_whole)

    # Save model if a path is provided
    if save_path is not None:
        joblib.dump(model, save_path)

    return model


class TestLGBM(unittest.TestCase):

    def setUp(self):
        from ...benchmarks import LearnwareBenchmark

        self.benchmark = LearnwareBenchmark()
        self.dataset_list = self.benchmark.get_dataset_list()

    def test_lgbm_classification(self):
        test_dataset = self.dataset_list[0]
        dataset_info = self.benchmark.get_data(test_dataset)
        X_train, y_train, X_val, y_val, X_test, y_test = (
            dataset_info["X_train"],
            dataset_info["y_train"],
            dataset_info["X_val"],
            dataset_info["y_val"],
            dataset_info["X_test"],
            dataset_info["y_test"],
        )

        performance_list = []
        for random_seed in range(3):
            model = train_lgb_model(
                X_train,
                y_train,
                X_val,
                y_val,
                "classification",
                save_path=None,
                regenerate=False,
                # random_seed=random_seed,
            )
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            performance_list.append(score)
        print(
            f"score={np.mean(performance_list)}, std={np.std(performance_list)}, min={np.min(performance_list)}, max={np.max(performance_list)}"
        )


# python -m General_hetero_learnware_main.baselines.self_training.lgbm

if __name__ == "__main__":
    suite = unittest.TestSuite()
    suite.addTest(TestLGBM("test_lgbm_classification"))
    unittest.TextTestRunner().run(suite)
