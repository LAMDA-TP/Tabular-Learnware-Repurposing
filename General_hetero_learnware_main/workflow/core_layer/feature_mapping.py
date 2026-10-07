import os
from loguru import logger
from copy import deepcopy
from .test_unit import (
    PartialSampleDetails,
    ModelParams,
    TrainingParams,
    ValidationParams,
    ExpParas,
)
from ...benchmarks import LearnwareBenchmark
from .test_unit_extended import class_mapping_test
from .test_unit import (
    generate_best_class_mapping,
    get_cls_transfer_mat_test_unit,
    train_mapping_test_unit,
)
from .model_reuse_runtime import (
    TableLinearWithActivation,
)
from ..config import MAPPING_INFO_CACHE_DIR
import hashlib
import json
import torch
from tqdm import tqdm
from typing import List
import numpy as np
import subprocess
import sys
from datetime import datetime


class MappingInfoFetcher:  # NOTE: See inline context for this implementation detail.

    PRESET_SEARCH_STRATEGY = ["heuristic", "brute_force"]
    PRESET_CONFIGS = [
        "market_identification_default",
        "market_identification_simple_validation",
    ]

    def __init__(
        self,
        source_model_training_strategy: str = "original",
        label_mapping_search_strategy: str = "heuristic",
        cuda_idx: int = 0,
        generate_cache: bool = True,
        source_dataset_loader_name: str = "tabzilla",
        target_dataset_loader_name: str = "tabzilla",
    ):
        if label_mapping_search_strategy not in self.PRESET_SEARCH_STRATEGY:
            raise ValueError(
                f"label_mapping_search_strategy  {self.PRESET_SEARCH_STRATEGY} ,  {label_mapping_search_strategy}"
            )
        self.source_model_training_strategy = source_model_training_strategy
        self.label_mapping_search_strategy = label_mapping_search_strategy
        self.cuda_idx = cuda_idx
        self.source_dataset_loader_name = source_dataset_loader_name
        self.target_dataset_loader_name = target_dataset_loader_name

        self.generate_cache = generate_cache

        dir_root = os.path.join(
            MAPPING_INFO_CACHE_DIR,
            f"source_model_training_strategy={source_model_training_strategy}",
        )
        os.makedirs(dir_root, exist_ok=True)
        self.cache_dir_root = os.path.join(
            dir_root,
            f"label_mapping_search_strategy={label_mapping_search_strategy}",
        )
        os.makedirs(self.cache_dir_root, exist_ok=True)

        self.source_benchmark = LearnwareBenchmark(dataloader_name=source_dataset_loader_name, cuda_idx=cuda_idx)
        self.target_benchmark = LearnwareBenchmark(dataloader_name=target_dataset_loader_name, cuda_idx=cuda_idx)
        logger.info(
            f"MappingInfoFetcher, label_mapping_search_strategy: {label_mapping_search_strategy}, cuda_idx: {cuda_idx}"
        )

    def set_config(
        self,
        preset_config_name: str = "market_identification_default",
        partial_sample_details: PartialSampleDetails = PartialSampleDetails(),
        model_params: ModelParams = None,
        training_params: TrainingParams = None,
        validation_params: ValidationParams = None,
        explanation: str = None,
    ):
        """Set configuration for feature mapping.

        Parameters
        ----------
        preset_config_name : str, optional
            Can be one of the following: ["market_identification_default", "market_identification_simple_validation"]
        partial_sample_details : PartialSampleDetails, optional
            Details about partial sampling, by default PartialSampleDetails(). It is used to generate the cache directory (not use selected_target_idx) and generate the mapping info.
        model_params : ModelParams, optional
            Model parameters, by default None
        training_params : TrainingParams, optional
            Training parameters, by default None
        validation_params : ValidationParams, optional
            Validation parameters, by default None
        explanation : str, optional
            Explanation text for the configuration, by default None

        Returns
        -------
        None
        """
        self._check_preset_config(
            preset_config_name,
            partial_sample_details,
            model_params,
            training_params,
            validation_params,
        )

        self.preset_config_name = preset_config_name

        if preset_config_name in self.PRESET_CONFIGS:
            (
                self.model_params,
                self.training_params,
                self.validation_params,
                explanation,
            ) = self._get_preset_config(preset_config_name)
        else:
            self.model_params = model_params
            self.training_params = training_params
            self.validation_params = validation_params

        self.training_params.cuda_idx = self.cuda_idx

        self.partial_sample_details = partial_sample_details

        self.cache_dir_current_config = self._get_cache_dir_current_config()

        self._print_preset_config(
            preset_config_name,
            self.model_params,
            self.training_params,
            self.validation_params,
            explanation,
        )

    def fetch_feature_mapping(
        self, user_task_name, learnware_task_name, random_seed, regenerate=False
    ):
        """Get or generate the mapping information between user task and learnware task.

        Parameters
        ----------
        user_task_name : str
            Name of the user task
        learnware_task_name : str
            Name of the learnware task
        random_seed : int
            Random seed for reproducibility
        regenerate : bool, optional
            Whether to force regenerate mapping even if cache exists, by default False

        Returns
        -------
        tuple
            A tuple containing:
            - align_model: The trained alignment model
            - mapping: The class mapping between user task and learnware task
        """
        return self._get_mapping_info(
            user_task_name, learnware_task_name, random_seed, regenerate
        )

    def generate_all_feature_mapping(
        self,
        learnware_task_name_list,
        user_task_name_list,
        regenerate=False,
        tmux_prefix="",
        n_tmux=2,
        cuda_idx_list=None,
    ):
        """Generate mappings for all user tasks, optionally in parallel tmux sessions.

        Parameters
        ----------
        n_tmux : int
            Number of tmux sessions to launch.
        cuda_idx_list : List[int], optional
            CUDA indices for sessions. If None, defaults to [0, 1, ..., n_tmux - 1].
        """
        if cuda_idx_list is None:
            cuda_idx_list = list(range(n_tmux))
        elif len(cuda_idx_list) < n_tmux:
            raise ValueError(
                f"cuda_idx_list length ({len(cuda_idx_list)}) must be >= n_tmux ({n_tmux})"
            )

        user_task_chunks = np.array_split(user_task_name_list, n_tmux)

        script_content = """
import sys
import os
from General_hetero_learnware_main.workflow.core_layer.feature_mapping import MappingInfoFetcher
from General_hetero_learnware_main.workflow.utils import PartialSampleDetails

user_tasks = sys.argv[1].split(',')
learnware_tasks = sys.argv[2].split(',')
regenerate = sys.argv[3] == 'True'
cuda_idx = int(sys.argv[4])
script_path = sys.argv[5]
preset_config_name = sys.argv[6]
label_mapping_search_strategy = sys.argv[7]
source_model_training_strategy = sys.argv[8]
partial_sample = sys.argv[9] == 'True'
n_sample_target = int(sys.argv[10])
selected_target_idx = int(sys.argv[11])
target_spec_use_unlabeled_data = sys.argv[12] == 'True'
source_dataset_loader_name = sys.argv[13]
target_dataset_loader_name = sys.argv[14]

fetcher = MappingInfoFetcher(
    source_model_training_strategy=source_model_training_strategy,
    label_mapping_search_strategy=label_mapping_search_strategy,
    cuda_idx=cuda_idx,
    generate_cache=True,
    source_dataset_loader_name=source_dataset_loader_name,
    target_dataset_loader_name=target_dataset_loader_name
)
fetcher.set_config(
    preset_config_name=preset_config_name,
    partial_sample_details=PartialSampleDetails(
        partial_sample=partial_sample,
        n_sample_target=n_sample_target,
        selected_target_idx=selected_target_idx,
        target_spec_use_unlabeled_data=target_spec_use_unlabeled_data
    )
)

for user_task in user_tasks:
    fetcher._get_mapping_info_for_single_user_task(
        user_task, 
        learnware_tasks,
        regenerate
    )

try:
    os.remove(script_path)
except FileNotFoundError:
    pass
"""

        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_path = f"run_mapping_{current_time}.py"
        with open(script_path, "w") as f:
            f.write(script_content)

        for i, (chunk, cuda_idx) in enumerate(zip(user_task_chunks, cuda_idx_list)):
            if len(tmux_prefix) > 0:
                session_name = f"{tmux_prefix}_{i}"
            else:
                session_name = f"mapping_{i}"
            user_tasks_str = ",".join(chunk)
            learnware_tasks_str = ",".join(learnware_task_name_list)

            subprocess.run(
                ["tmux", "kill-session", "-t", session_name], stderr=subprocess.DEVNULL
            )

            subprocess.run(["tmux", "new-session", "-d", "-s", session_name])

            cmd = f"python {script_path} '{user_tasks_str}' '{learnware_tasks_str}' {regenerate} {cuda_idx} '{script_path}' '{self.preset_config_name}' '{self.label_mapping_search_strategy}' '{self.source_model_training_strategy}' '{self.partial_sample_details.partial_sample}' {self.partial_sample_details.n_sample_target} {self.partial_sample_details.selected_target_idx} '{self.partial_sample_details.target_spec_use_unlabeled_data}' '{self.source_dataset_loader_name}' '{self.target_dataset_loader_name}'"
            subprocess.run(["tmux", "send-keys", "-t", session_name, cmd, "C-m"])

        logger.info(
            f"Started {n_tmux} tmux sessions for mapping tasks on CUDA devices {cuda_idx_list[:n_tmux]}"
        )

    def validate_all_feature_mapping(
        self,
        learnware_task_name_list,
        user_task_name_list,
    ):
        for user_task_name in tqdm(user_task_name_list, desc="User Tasks"):
            for learnware_task_name in tqdm(
                learnware_task_name_list, desc="Learnware Tasks"
            ):
                for random_seed in range(5):
                    self._get_mapping_info(
                        user_task_name,
                        learnware_task_name,
                        random_seed,
                        regenerate=False,
                    )
    
    def get_cls_transfer_mat(self, user_task_name, learnware_task_name, random_seed):
        model_params, training_params, validation_params = self._get_config_paras()
        validation_params.val_model = self.source_benchmark.get_model(
            learnware_task_name, self.source_model_training_strategy
        )
        cls_transfer_mat, tgt_cls_ratio = get_cls_transfer_mat_test_unit(
            learnware_task_name,
            user_task_name,
            partial_sample_details=self.partial_sample_details,
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            source_model_training_strategy=self.source_model_training_strategy,
            source_dataset_loader_name=self.source_dataset_loader_name,
            target_dataset_loader_name=self.target_dataset_loader_name,
            random_seed=random_seed,
        )
        return cls_transfer_mat, tgt_cls_ratio
    
    def get_aligned_model(self, user_task_name, learnware_task_name, random_seed, class_mapping_arr):
        model_params, training_params, validation_params = self._get_config_paras()
        validation_params.val_model = self.source_benchmark.get_model(
            learnware_task_name, self.source_model_training_strategy
        )
        best_model, _, _ = train_mapping_test_unit(
            source_dataset_name=learnware_task_name,
            target_dataset_name=user_task_name,
            source_dataset_loader_name=self.source_dataset_loader_name,
            target_dataset_loader_name=self.target_dataset_loader_name,
            training_data_type="spec",
            class_mapping_arr=class_mapping_arr,
            partial_sample_details=self.partial_sample_details,
            model_params=model_params,
            training_params=training_params,
            validation_params=validation_params,
            source_model_training_strategy=self.source_model_training_strategy,
            random_seed=random_seed,
        )
        return best_model
    
    def _check_preset_config(
        self,
        preset_config_name: str,
        partial_sample_details: PartialSampleDetails,
        model_params: ModelParams,
        training_params: TrainingParams,
        validation_params: ValidationParams,
    ):
        if preset_config_name in self.PRESET_CONFIGS:
            return True

        if any(
            param is None
            for param in [
                partial_sample_details,
                model_params,
                training_params,
                validation_params,
            ]
        ):
            raise ValueError(
                "When preset_config_name is custom, all explicit config params must be provided.\n"
                f"Preset options: {self.PRESET_CONFIGS}\n"
                f"Current preset_config_name: {preset_config_name}"
            )

        return True

    def _get_default_config(self):
        model_params = ModelParams(
            train_model_type="table_linear"
        )  # train_model_type: "table_linear", hidden_dim_strategy: "average"

        training_params = TrainingParams(
            manifold_coef=1e-2, verbose=0
        )  # epochs: 200, lr: 1e-1, cond_mmd_coef: 10, manifold_coef: 1e-2, cuda_idx: None, verbose: 0

        validation_params = ValidationParams(
            validation=False, use_rkme=True, val_monitor_test=False
        )  # validation: False, use_rkme: True, val_monitor_test: False, final_eval: True, start_val_epoch: 50, min_val_epoch: 100, patient: 30, smoothed_coef: 0.8, val_model: None
        return model_params, training_params, validation_params

    def _get_preset_config(self, preset_config_name: str):
        """
        Get preset mapping/training/validation configuration.

        Parameters
        ----------
        preset_config_name : str
            Preset config name. Supported values:
            - "market_identification_default"
            - "market_identification_simple_validation"

        Returns
        -------
        tuple
            Tuple containing:
            - ModelParams
            - TrainingParams
            - ValidationParams

        Notes
        -----
        For "market_identification_default":
        - Uses default parameters without validation.

        For "market_identification_simple_validation":
        - Starts from defaults.
        - Enables validation (validation=True).
        - Uses current-epoch validation score only (smoothed_coef=0).
        """
        if preset_config_name == "market_identification_default":
            model_params, training_params, validation_params = (
                self._get_default_config()
            )
            explanation = "Use default config without validation."

        elif preset_config_name == "market_identification_simple_validation":
            model_params, training_params, validation_params = (
                self._get_default_config()
            )
            validation_params.validation = True
            validation_params.smoothed_coef = (
                0  # Use current-epoch validation score only (no smoothing).
            )
            explanation = "Use default config with validation enabled (no smoothing)."

        return model_params, training_params, validation_params, explanation

    def _print_preset_config(
        self,
        preset_config_name: str,
        model_params: ModelParams,
        training_params: TrainingParams,
        validation_params: ValidationParams,
        explanation: str,
    ):
        logger.info(f"Preset Config Name: {preset_config_name}")
        logger.info(f"Model Params: {model_params}")
        logger.info(f"Training Params: {training_params}")
        logger.info(f"Validation Params: {validation_params}")
        logger.info(f"Explanation: {explanation}")
        print()

    def _get_config_paras(self):
        model_params = deepcopy(self.model_params)
        training_params = deepcopy(self.training_params)
        validation_params = deepcopy(self.validation_params)
        return model_params, training_params, validation_params

    def _get_mapping_info_for_single_user_task(
        self,
        user_task_name,
        learnware_task_name_list,
        regenerate=False,
    ):
        for learnware_task_name in tqdm(
            learnware_task_name_list, desc="Processing Learnware Tasks"
        ):
            for random_seed in range(5):
                self.partial_sample_details.selected_target_idx = random_seed
                self._get_mapping_info(
                    user_task_name, learnware_task_name, random_seed, regenerate
                )

    def _get_mapping_info(
        self, user_task_name, learnware_task_name, random_seed, regenerate=False
    ):
        """Get or generate the mapping information between user task and learnware task.

        Parameters
        ----------
        user_task_name : str
            Name of the user task
        learnware_task_name : str
            Name of the learnware task
        random_seed : int
            Random seed for reproducibility
        regenerate : bool, optional
            Whether to force regenerate mapping even if cache exists, by default False

        Returns
        -------
        tuple
            A tuple containing:
            - align_model: The trained alignment model
            - mapping: The class mapping between user task and learnware task
        """
        model_file_name, mapping_file_name = self._get_res_file_name(
            user_task_name, learnware_task_name, random_seed
        )
        if (
            os.path.exists(model_file_name)
            and os.path.exists(mapping_file_name)
            and not regenerate
        ):
            logger.info(
                f"Loading mapping: user task {user_task_name} -> learnware task {learnware_task_name} (seed={random_seed})"
            )
            align_model, mapping = self._load_mapping_info(
                user_task_name, learnware_task_name, random_seed
            )
        else:
            logger.info(
                f"Generating mapping: user task {user_task_name} -> learnware task {learnware_task_name} (seed={random_seed})"
            )
            align_model, mapping = self._generate_mapping_info(
                user_task_name, learnware_task_name, random_seed
            )
            if self.generate_cache:
                torch.save(align_model.state_dict(), model_file_name)
                torch.save(mapping, mapping_file_name)
                logger.info(
                    f"Saving mapping: user task {user_task_name} -> learnware task {learnware_task_name} (seed={random_seed})"
                )
        return align_model, mapping

    def _generate_mapping_info(
        self,
        user_task_name,
        learnware_task_name,
        random_seed,
    ):
        model_params, training_params, validation_params = self._get_config_paras()
        validation_params.val_model = self.source_benchmark.get_model(
            learnware_task_name, self.source_model_training_strategy
        )
        if self.label_mapping_search_strategy == "brute_force":
            exp_paras = ExpParas(
                model_paras=model_params,
                training_paras=training_params,
                validation_paras=validation_params,
            )
            best_model, res = class_mapping_test(
                learnware_task_name,
                user_task_name,
                source_dataset_loader_name=self.source_dataset_loader_name,
                target_dataset_loader_name=self.target_dataset_loader_name,
                partial_sample_details=self.partial_sample_details,
                exp_paras=exp_paras,
                fig_dir=None,
                random_seed=random_seed,
                source_model_training_strategy=self.source_model_training_strategy,
            )
            best_class_mapping = res["summary"]["best_class_mapping"]
            return best_model, best_class_mapping

        elif self.label_mapping_search_strategy == "heuristic":
            # import time
            # from thop import profile

            # start_time_total = time.time()
            cls_transfer_mat, tgt_cls_ratio = self.get_cls_transfer_mat(
                user_task_name, learnware_task_name, random_seed
            )
            # end_time_cls_transfer = time.time()
            # print(f"\n cls transfer time:{end_time_cls_transfer - start_time_total}")
            
            print(cls_transfer_mat)
            print(tgt_cls_ratio)
            best_class_mapping = generate_best_class_mapping(
                cls_transfer_mat, tgt_cls_ratio
            )
            print(best_class_mapping)
            print(self.partial_sample_details)

            # end_time_best_cls_mapping = time.time()
            # print(f"\n best cls mapping time:{end_time_best_cls_mapping - end_time_cls_transfer}")
            
            best_model = self.get_aligned_model(
                user_task_name, learnware_task_name, random_seed, best_class_mapping
            )

            # end_time_total = time.time()
            # print(f"\n get_aligned_model time:{end_time_total - end_time_best_cls_mapping}")
            # total_adapt_time = end_time_total - start_time_total
            # print(f"\n✅ Total Adaptation Time: {total_adapt_time:.4f} seconds")

        
            
            # device = next(best_model.parameters()).device 
            # input_tensor = torch.randn(1, D).to(device) 
            
            # flops, params = profile(best_model, inputs=(input_tensor, ), verbose=False)
            
            # total_trainable_params = sum(
            #     p.numel() for p in best_model.parameters() if p.requires_grad
            # )
            
            # print("\n📊 Model Parameter Statistics:")
            # print(f"  Total Trainable Parameters: {total_trainable_params:,} ({total_trainable_params / 1_000_000:.2f} M)")
            # print(f"  FLOPs (per sample): {flops / 1_000_000:.4f} M") # MegaFLOPs
            # # ------------------------------

            # if torch.cuda.is_available():
            #     peak_vram_bytes = torch.cuda.max_memory_allocated(0) 
            #     peak_vram_mb = peak_vram_bytes / (1024**2)
            #     print(f"  Peak VRAM (GPU RAM): {peak_vram_mb:.2f} MB")
            # # ------------------------------------
            return best_model, best_class_mapping

    def _load_mapping_info(self, user_task_name, learnware_task_name, random_seed):
        model_file_name, mapping_file_name = self._get_res_file_name(
            user_task_name, learnware_task_name, random_seed
        )
        user_task_meta_data = self.target_benchmark.get_metadata(user_task_name)
        learnware_task_meta_data = self.source_benchmark.get_metadata(learnware_task_name)
        user_task_dim = user_task_meta_data["num_features"]
        learnware_task_dim = learnware_task_meta_data["num_features"]
        use_cuda = torch.cuda.is_available() and self.cuda_idx < torch.cuda.device_count()
        device = f"cuda:{self.cuda_idx}" if use_cuda else "cpu"
        align_model = TableLinearWithActivation(
            input_dim=user_task_dim, output_dim=learnware_task_dim
        ).to(device)
        state_dict = torch.load(model_file_name, map_location=device)
        profiling_keys = [
            key
            for key in state_dict.keys()
            if key.endswith("total_ops") or key.endswith("total_params")
        ]
        for profiling_key in profiling_keys:
            state_dict.pop(profiling_key, None)
        align_model.load_state_dict(state_dict)
        mapping = torch.load(mapping_file_name, map_location=device)
        return align_model, mapping

    def _get_cache_dir_current_config(self):
        """

        Returns
        -------
        str
            

        Raises
        ------
        AttributeError
            preset_config_name
        """
        model_params, training_params, validation_params = self._get_config_paras()
        config_dict = {
            "model_params": model_params.to_dict(),
            "training_params": training_params.to_dict(),
            "validation_params": validation_params.to_dict(),
            "source_dataset_loader_name": self.source_dataset_loader_name,
            "target_dataset_loader_name": self.target_dataset_loader_name,
        }
        print(config_dict)
        config_hash = hashlib.md5(
            json.dumps(config_dict, sort_keys=True).encode()
        ).hexdigest()

        base_cache_dir = os.path.join(
            self.cache_dir_root,
            f"preset_config_name={self.preset_config_name}_{config_hash}",
        )

        details = self.partial_sample_details
        if not details.partial_sample:
            sample_details_components = [
                f"partial_sample={details.partial_sample}",
                str(details.target_spec_use_unlabeled_data),
            ]
        else:
            sample_details_components = [
                f"partial_sample={details.partial_sample}",
                str(details.n_sample_target),
                str(details.target_spec_use_unlabeled_data),
            ]
        sample_details_path = "__".join(sample_details_components)

        final_cache_dir = os.path.join(base_cache_dir, sample_details_path)

        try:
            os.makedirs(final_cache_dir, exist_ok=True)
        except OSError as e:
            logger.error(f": {e}")
            raise

        return final_cache_dir

    def _get_res_file_name(self, user_task_name, learnware_task_name, random_seed):
        current_dir = os.path.join(self.cache_dir_current_config, f"{user_task_name}")
        os.makedirs(current_dir, exist_ok=True)
        model_file_name = os.path.join(
            current_dir,
            f"{learnware_task_name}_{random_seed}_align_model.pth",
        )
        mapping_file_name = os.path.join(
            current_dir,
            f"{learnware_task_name}_{random_seed}_mapping_list.pth",
        )
        return model_file_name, mapping_file_name

