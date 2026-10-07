import argparse
from .top_layer import (
    GeneralHeteroLearnwareMarket,
    ReuserFactory,
    DataBundleManager,
    PartialSampleDetails,
)
from ..benchmarks import LearnwareBenchmark
import numpy as np
from .config import CORE_EXPERIMENT_RES_DIR
import pandas as pd
import os
import json
import datetime
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class ScenarioInfo:
    learnware_tasks_dataloader_name: str
    user_tasks_dataloader_name: str
    learnware_task_names: List[str]
    user_task_names: List[str]


class Workflow:

    TEST_SCENARIOS_LIST = ["basic_full", "basic_partial", "extended_partial", "extended_full"]

    def __init__(
        self,
        test_scenario_name: str,
        scenario_info: ScenarioInfo = None,
        preset_mapping_config_name: str = "market_identification_simple_validation",
        recommend_models_num: int = 5,
        reuse_method: str = "best validation performance",
        cuda_idx: int = 0,
        save_res: bool = True,
        n_learnwares: int = None,
        learnware_sample_random_seed: int = 42,
    ):
        """
        Args:
            test_scenario_name: Scenario name. Supported presets include
                "basic_full", "basic_partial", "extended_full", and "extended_partial".
            preset_mapping_config_name: Preset feature-mapping config, such as
                "market_identification_simple_validation" or "market_identification_default".
            reuse_method: Reuse strategy, for example "average ensemble" or
                "best validation performance".
        """
        self.test_scenario_name = test_scenario_name
        self.scenario_info = scenario_info
        self._check_scenario()

        self.cuda_idx = cuda_idx
        self.preset_mapping_config_name = preset_mapping_config_name
        self.recommend_models_num = recommend_models_num
        self.reuse_method = reuse_method
        self.save_res = save_res
        self.n_learnwares = n_learnwares
        self.learnware_sample_random_seed = learnware_sample_random_seed
        self._initialize()
        self.count=0
        self.val=0.0

    def run(
        self,
        user_task_names: List[str],
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        reuser_final_predictions_method: str = "average",
        reuser_fit_kwargs: dict = {},
        user_model_type: str = "default",
    ):
        """Run the workflow for a list of user tasks and persist incremental results."""
        main_dir = CORE_EXPERIMENT_RES_DIR
        os.makedirs(main_dir, exist_ok=True)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        exp_params = {
            "test_scenario_name": self.test_scenario_name,
            "preset_mapping_config_name": self.preset_mapping_config_name,
            "recommend_models_num": self.recommend_models_num,
            "reuse_method": self.reuse_method,
            "save_res": self.save_res,
            "user_task_names": user_task_names,
            "partial_sample": partial_sample_details.partial_sample if hasattr(partial_sample_details, "partial_sample") else False,
            "n_sample_target": partial_sample_details.n_sample_target if hasattr(partial_sample_details, "n_sample_target") else 100,
            "reuser_final_predictions_method": reuser_final_predictions_method,
            "reuser_fit_kwargs": reuser_fit_kwargs,
            "user_model_type": user_model_type
        }
        
        if self.save_res:
            reuse_tag = self.reuse_method.replace(" ", "_")
            file_prefix = f"{timestamp}_{self.test_scenario_name}_{reuse_tag}"
            json_path = os.path.join(main_dir, f"{file_prefix}.json")
            with open(json_path, 'w') as f:
                json.dump(exp_params, f, indent=4)
        
        results_dict = {}
        for user_task_name in user_task_names:
            results_dict[user_task_name] = self._run_single_user_task(
                user_task_name, partial_sample_details, reuser_final_predictions_method, reuser_fit_kwargs, user_model_type
            )
            if self.save_res:
                df = self.convert_results_to_df(results_dict)
                csv_path = os.path.join(main_dir, f"{file_prefix}.csv")
                df.to_csv(csv_path, index=False)
        
        return results_dict

    def get_user_tasks(self):
        return self.user_tasks

    ##################
    # Initialization #
    ##################

    def _check_scenario(self):
        """Check if the test scenario name is valid or if custom scenario info is provided

        Args:
            test_scenario_name: Test scenario name
            scenario_info: Custom scenario information

        Raises:
            ValueError: When test scenario name is invalid and no custom scenario info is provided
        """
        if (
            self.test_scenario_name not in self.TEST_SCENARIOS_LIST
            and self.scenario_info is None
        ):
            raise ValueError(
                f"Invalid test scenario name: {self.test_scenario_name}. Supported scenarios are: {self.TEST_SCENARIOS_LIST}, or provide custom scenario_info"
            )

    def _initialize(self):
        """Initialize benchmarks, scenario task lists, and the learnware market."""
        if self.scenario_info is None:
            learnware_tasks, user_tasks, dataloader_info = self._get_scenario_config()
            learnware_tasks_dataloader_name = dataloader_info["learnware"]
            user_tasks_dataloader_name = dataloader_info["user"]
        else:
            learnware_tasks = self.scenario_info.learnware_task_names
            user_tasks = self.scenario_info.user_task_names
            learnware_tasks_dataloader_name = (
                self.scenario_info.learnware_tasks_dataloader_name
            )
            user_tasks_dataloader_name = self.scenario_info.user_tasks_dataloader_name
            
        learnware_tasks = self._sample_learnware_tasks(learnware_tasks)

        self.market = self._initialize_market(
            learnware_tasks, learnware_tasks_dataloader_name, user_tasks_dataloader_name
        )
        self.user_tasks = user_tasks
        self.user_tasks_dataloader_name = user_tasks_dataloader_name
        
    def _sample_learnware_tasks(self, learnware_tasks):
        """Sample learnware tasks"""
        if self.n_learnwares is None:
            return learnware_tasks
        else:
            rng=np.random.default_rng(seed=self.learnware_sample_random_seed)
            return rng.choice(learnware_tasks, size=self.n_learnwares, replace=False)

    def _get_scenario_config(self):
        """Resolve dataloader names and task lists for the configured scenario."""
        if self.test_scenario_name != "basic":
            print(
                "Warning: this package focuses on the basic scenario, "
                f"but got {self.test_scenario_name}."
            )

        dataloader_info = {
            "basic_partial": {"learnware": "tabzilla", "user": "tabzilla"},
            "basic_full": {"learnware": "tabzilla", "user": "tabzilla"},
            "extended_partial": {"learnware": "tabzilla", "user": "talent"},
            "extended_full": {"learnware": "tabzilla", "user": "talent"},
        }.get(self.test_scenario_name, {"learnware": "tabzilla", "user": "tabzilla"})

        learnware_tasks, user_tasks = self._get_learnware_and_user_list()

        return learnware_tasks, user_tasks, dataloader_info

    def _initialize_market(self, learnware_tasks, learnware_tasks_dataloader_name, user_tasks_dataloader_name):
        """Build and configure the learnware market instance."""
        market = GeneralHeteroLearnwareMarket(
            dataloader_name=learnware_tasks_dataloader_name,
            learnware_task_name_list=learnware_tasks,
            cuda_idx=self.cuda_idx,
        )
        market.set_config(
            source_model_training_strategy="original",
            label_mapping_search_strategy="heuristic",
            generate_cache=True,
            user_dataset_loader_name=user_tasks_dataloader_name,
        )
        return market

    def _get_learnware_and_user_list(self):
        """Get learnware task list and user task list
        
        Retrieve the appropriate learnware task list and user task list based on the test scenario name.
        
        Returns
        -------
        learnware_tasks : list
            List of learnware tasks, containing multiple dataset names
        user_tasks : list
            List of user tasks, containing multiple dataset names
            
        Notes
        -----
        For basic_partial and basic_full scenarios, task lists are obtained from the tabzilla dataset;
        For the extended scenario, learnware tasks are obtained from the talent dataset, and user tasks
        are a combination of tabzilla's learnware and user tasks.
        """
        from .utils import get_learnware_and_user_list

        if self.test_scenario_name == "basic_partial" or self.test_scenario_name == "basic_full":
            tabzilla_learnware_tasks, tabzilla_user_tasks = get_learnware_and_user_list(
                n_classes=2,
                config_name="full_data" if self.test_scenario_name == "basic_full" else "partial_data",
            )
            return tabzilla_learnware_tasks, tabzilla_user_tasks
        elif self.test_scenario_name == "extended_partial" or self.test_scenario_name == "extended_full":
            from .utils.dataset_utils import get_binary_learnware_and_user_list_across_dataloader
            
            learnware_tasks, user_tasks = get_binary_learnware_and_user_list_across_dataloader()
            return learnware_tasks, user_tasks
        else:
            raise ValueError(f"Unsupported test scenario: {self.test_scenario_name}")

    ##################
    # Main Workflow #
    ##################

    def _run_single_user_task(
        self,
        user_task_name: str,
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        reuser_final_predictions_method: str = "average",
        reuser_fit_kwargs: dict = {},
        user_model_type: str = "default",
    ):
        """
        Run recommendation and reuse for a single user task over 5 random seeds.

        Args:
            user_task_name: User-task dataset name.
            partial_sample_details: Partial-sample configuration.
            reuser_final_predictions_method: Final ensembling method
                ("average" or "concatenate").
            reuser_fit_kwargs: Extra kwargs forwarded to reuser fitting.
            user_model_type: User model source, e.g. "default" or "tabpfn_basic".

        Returns:
            dict: Mean and std performance metrics aggregated across seeds.
        """
        results = []
        for i in range(5):
            partial_sample_details.selected_target_idx = i
            
            model_bundles,refuse = self.market.recommend(
                user_task_name=user_task_name,
                user_partial_sample_details=partial_sample_details,
                preset_mapping_config_name=self.preset_mapping_config_name,
                k_top_models=self.recommend_models_num,
                random_seed=i,
            )

            validation_data, test_data = self._get_data(
                user_task_name, partial_sample_details
            )

            if user_model_type == "default":
                if partial_sample_details.partial_sample:
                    user_model = LearnwareBenchmark(
                        dataloader_name=self.user_tasks_dataloader_name,
                        cuda_idx=self.cuda_idx,
                    ).get_model_partial_sample(
                        user_task_name,
                        selected_idx=i,
                        n_samples=partial_sample_details.n_sample_target,
                    )
                else:
                    user_model = LearnwareBenchmark(
                        dataloader_name=self.user_tasks_dataloader_name,
                        cuda_idx=self.cuda_idx,
                    ).get_model(user_task_name)

                # reuser_fit_kwargs["user_task_name"] = user_task_name
                # reuser_fit_kwargs["random_seed"] = i
                # reuser_fit_kwargs["partial_sample"] = partial_sample_details.partial_sample
                
                result = self._train_and_evaluate_reuser(
                    model_bundles,
                    validation_data,
                    test_data,
                    user_model,
                    reuser_final_predictions_method,
                    reuser_fit_kwargs,
                    partial_sample_details,
                )
                
            elif user_model_type == "tabpfn_basic" or user_model_type == "tabpfn_best_maxtime=30" or user_model_type == "tabpfn_best_maxtime=200":
                from ..paper_experiment.read_results import ResultsReader
                
                if user_model_type == "tabpfn_basic":
                    version = "basic"
                elif user_model_type == "tabpfn_best_maxtime=30":
                    version = "best_maxtime=30"
                elif user_model_type == "tabpfn_best_maxtime=200":
                    version = "best_maxtime=200"
                
                reader = ResultsReader(
                    method="tabpfn", 
                    version=version, 
                    partial_sample=partial_sample_details.partial_sample
                )
                
                user_predictions = reader.read_results(
                    dataset=user_task_name,
                    random_seed=i
                )
                
                result = self._train_and_evaluate_reuser_with_predictions(
                    model_bundles,
                    validation_data,
                    test_data,
                    user_predictions,
                    reuser_final_predictions_method,
                    reuser_fit_kwargs,
                    partial_sample_details,
                )
            elif user_model_type == "linear":
                from ..paper_experiment.read_results import ResultsReader
                
                reader = ResultsReader(
                    method="linear", 
                    partial_sample=partial_sample_details.partial_sample
                )
                
                user_predictions = reader.read_results(
                    dataset=user_task_name,
                    random_seed=i
                )
                
                result = self._train_and_evaluate_reuser_with_predictions(
                    model_bundles,
                    validation_data,
                    test_data,
                    user_predictions,
                    reuser_final_predictions_method,
                    reuser_fit_kwargs,
                    partial_sample_details,
                )
            elif user_model_type == "lightgbm_default" or user_model_type == "lightgbm_original" or user_model_type == "lightgbm_tuned":
                from ..paper_experiment.read_results import ResultsReader
                
                if user_model_type == "lightgbm_default":
                    lgb_version = "default"
                elif user_model_type == "lightgbm_original":
                    lgb_version = "original"
                elif user_model_type == "lightgbm_tuned":
                    lgb_version = "tuned"
                reader = ResultsReader(
                    method="lgb", 
                    version=lgb_version, 
                    partial_sample=partial_sample_details.partial_sample
                )
                
                user_predictions = reader.read_results(
                    dataset=user_task_name,
                    random_seed=i
                )
                
                result = self._train_and_evaluate_reuser_with_predictions(
                    model_bundles,
                    validation_data,
                    test_data,
                    user_predictions,
                    reuser_final_predictions_method,
                    reuser_fit_kwargs,
                    partial_sample_details,
                    # user_task_name,
                )
            else:
                raise ValueError(f"Unsupported user model type: {user_model_type}")
            
            results.append(result)
            # if not refuse:
            #     results.append(result)

            if result["final_performance"] > result["user_performance"]:
                self.count+=1
                self.val+=result["final_performance"] - result["user_performance"]

        if results == []:
            return {
                "learnware_performance": (float('nan'), float('nan')),
                "user_performance": (float('nan'), float('nan')),
                "final_performance": (float('nan'), float('nan')),
            }

        results_dict = {}
        for result in results:
            for key in result.keys():
                if key not in results_dict:
                    results_dict[key] = []
                results_dict[key].append(result[key])

        for key in results_dict.keys():
            results_dict[key] = np.mean(results_dict[key]), np.std(results_dict[key])

        return results_dict

    def _get_data(
        self,
        user_task,
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    ):
        """Load validation and test bundles for a user task."""
        data_bundle_manager = DataBundleManager(
            dataloader_name=self.user_tasks_dataloader_name, cuda_idx=self.cuda_idx
        )
        validation_data = data_bundle_manager.get_validation_data(
            task_name=user_task,
            partial_sample_details=partial_sample_details,
        )
        test_data = data_bundle_manager.get_test_data(
            task_name=user_task,
        )
        return validation_data, test_data

    def _train_and_evaluate_reuser(
        self,
        model_bundles,
        validation_data,
        test_data,
        user_model,
        reuser_final_predictions_method: str = "average",
        reuser_fit_kwargs: dict = {},
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
    ):
        """Fit a reuser with a user model and return evaluation metrics."""
        model_assemble_reuser = ReuserFactory.create_reuser(
            method_name=self.reuse_method,
            model_bundle_list=model_bundles,
            ensemble_with_user_model_method=reuser_final_predictions_method,
            partial_sample_details=partial_sample_details,
        )

        model_assemble_reuser.fit(validation_data, user_model=user_model, **reuser_fit_kwargs)

        user_predictions = user_model.predict_proba(test_data.X)
        final_predictions, learnware_predictions = model_assemble_reuser.predict(
            test_data, user_predictions
        )

        results = {
            "learnware_performance": model_assemble_reuser.get_performance(
                learnware_predictions, test_data
            ),
            "user_performance": model_assemble_reuser.get_performance(
                user_predictions, test_data
            ),
            "final_performance": model_assemble_reuser.get_performance(
                final_predictions, test_data
            ),
        }

        return results

    def _train_and_evaluate_reuser_with_predictions(
        self,
        model_bundles,
        validation_data,
        test_data,
        user_predictions,
        reuser_final_predictions_method: str = "average",
        reuser_fit_kwargs: dict = {},
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        # user_task_name="",
    ):
        """Fit a reuser with precomputed user predictions and evaluate results."""
        model_assemble_reuser = ReuserFactory.create_reuser(
            method_name=self.reuse_method,
            model_bundle_list=model_bundles,
            ensemble_with_user_model_method=reuser_final_predictions_method,
            partial_sample_details=partial_sample_details,
            # user_task_name=user_task_name,
        )

        model_assemble_reuser.fit(validation_data, **reuser_fit_kwargs)

        final_predictions, learnware_predictions = model_assemble_reuser.predict(
            test_data, user_predictions
        )

        results = {
            "learnware_performance": model_assemble_reuser.get_performance(
                learnware_predictions, test_data
            ),
            "user_performance": model_assemble_reuser.get_performance(
                user_predictions, test_data
            ),
            "final_performance": model_assemble_reuser.get_performance(
                final_predictions, test_data
            ),
        }

        return results

    #########
    # Utils #
    #########

    def convert_results_to_df(self, results_dict):
        rows = []

        for dataset_name, metrics in results_dict.items():
            learnware_mean, learnware_std = metrics["learnware_performance"]
            user_mean, user_std = metrics["user_performance"]
            final_mean, final_std = metrics["final_performance"]

            row = {
                "Dataset Name": dataset_name,
                "Learnware Mean": round(learnware_mean * 100, 2),
                "Learnware Std": round(learnware_std * 100, 2),
                "User Mean": round(user_mean * 100, 2),
                "User Std": round(user_std * 100, 2),
                "Final Mean": round(final_mean * 100, 2),
                "Final Std": round(final_std * 100, 2),
            }
            rows.append(row)

        return pd.DataFrame(rows)


def run_core_result(
    setting: str,
    cuda_idx: int = 0,
    num_tasks: Optional[int] = None,
):
    """Run one core setting: full or partial."""
    if setting not in {"full", "partial"}:
        raise ValueError(f"Unsupported setting: {setting}")

    is_partial = setting == "partial"
    workflow = Workflow(
        test_scenario_name="basic_partial" if is_partial else "basic_full",
        preset_mapping_config_name="market_identification_simple_validation",
        recommend_models_num=5,
        reuse_method="average ensemble",
        cuda_idx=cuda_idx,
        save_res=True,
    )

    user_task_names = workflow.get_user_tasks()
    if num_tasks is not None:
        user_task_names = user_task_names[:num_tasks]

    run_kwargs = {}
    if is_partial:
        run_kwargs["partial_sample_details"] = PartialSampleDetails(
            partial_sample=True,
            n_sample_target=100,
        )
        run_kwargs["user_model_type"] = "tabpfn_basic"

    print(f"[run] setting={setting}, n_tasks={len(user_task_names)}")
    return workflow.run(user_task_names, **run_kwargs)


def run_core_results(
    setting: str = "both",
    cuda_idx: int = 0,
    num_tasks: Optional[int] = None,
):
    """Run core results for full/partial/both settings."""
    _enable_cpu_deserialize_fallback_if_needed()

    if setting in {"full", "both"}:
        run_core_result("full", cuda_idx=cuda_idx, num_tasks=num_tasks)
    if setting in {"partial", "both"}:
        run_core_result("partial", cuda_idx=cuda_idx, num_tasks=num_tasks)


def _enable_cpu_deserialize_fallback_if_needed():
    """Enable torch CPU deserialization fallback on machines without CUDA."""
    try:
        import io
        import torch
    except ImportError:
        return

    if torch.cuda.is_available():
        return

    torch.storage._load_from_bytes = lambda b: torch.load(
        io.BytesIO(b),
        map_location="cpu",
    )


def _build_cli_parser():
    parser = argparse.ArgumentParser(
        description="Run core experiments for full/partial settings."
    )
    parser.add_argument(
        "--setting",
        choices=["full", "partial", "both"],
        default="both",
        help="Which setting to run. Default runs both.",
    )
    parser.add_argument(
        "--cuda-idx",
        type=int,
        default=0,
        help="CUDA device index.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Optional cap on user task count. Default runs all tasks.",
    )
    return parser


# python -m General_hetero_learnware_main.workflow.main
if __name__ == "__main__":
    cli_args = _build_cli_parser().parse_args()
    run_core_results(
        setting=cli_args.setting,
        cuda_idx=cli_args.cuda_idx,
        num_tasks=cli_args.num_tasks,
    )
