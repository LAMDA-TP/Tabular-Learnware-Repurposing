import os
import json
import csv
import pandas as pd
# Set pandas display options to show all content
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
from ...benchmarks import LearnwareBenchmark

ROOT_DIR = os.path.abspath(os.path.join(__file__, ".."))
DATASET_LIST_DIR = os.path.join(ROOT_DIR, "dataset_list")
os.makedirs(DATASET_LIST_DIR, exist_ok=True)


# datasets that cannot be used for generating labeled specificaitons due to the extreme class imbalance
INVALID_DATASETS = [
    "openml__solar-flare__2068",  # training data: Counter({0.0: 848, 1.0: 3, 2.0: 1})
    "openml__anneal__2867",  # training data: Counter({2.0: 546, 1.0: 80, 3.0: 54, 4.0: 32, 0.0: 6})
    "openml__cjs__14967",  # test data: Column 29 is entirely NaN and cannot be filled.
    "openml__shuttle__146212",  # training data: Counter({0.0: 36468, 3.0: 7123, 4.0: 2613, 2.0: 137, 1.0: 40, 6.0: 11, 5.0: 8})
    "openml__ecoli__145977",  # training data: Counter({0.0: 113, 1.0: 62, 7.0: 42, 4.0: 27, 5.0: 16, 6.0: 4, 3.0: 2, 2.0: 2})
    "openml__libras__360948",  # training data: Counter({4.0: 81, 5.0: 53, 6.0: 47, 7.0: 30, 3.0: 27, 0.0: 22, 2.0: 13, 8.0: 10, 1.0: 3, 9.0: 2})
    "openml__poker-hand__9890",  # training data: Counter({0.0: 410961, 2.0: 346477, 3.0: 39064, 4.0: 17306, 5.0: 3182, 6.0: 1640, 7.0: 1168, 8.0: 188, 9.0: 14, 1.0: 7})
]

# datasets that cannot be used for generating labeled specifications for sampled data
INVALID_SAMPLED_DATASETS = [
    "openml__Satellite__167211",  # whole: Counter({1.0: 4019, 0.0: 61})   # sampled: Counter({1.0: 99, 0.0: 1})
]


def get_task_list(
    task_type="classification", n_classes=2, num_inst_th=200, regenerate=False
):
    if task_type not in ["classification", "regression"]:
        raise ValueError("task_type should be 'classification' or 'regression'")
    if task_type == "regression":
        json_file = f"{task_type}_list_th_{num_inst_th}.json"
    else:
        json_file = f"{task_type}_list_{n_classes}_th_{num_inst_th}.json"
    json_file_path = os.path.join(DATASET_LIST_DIR, json_file)

    if n_classes == 2:
        temp_classes = 1
    else:
        temp_classes = n_classes

    if os.path.exists(json_file_path) and not regenerate:
        with open(json_file_path, "r") as file:
            task_list = json.load(file)
    else:
        benchmark = LearnwareBenchmark()
        dataset_list = benchmark.get_dataset_list()
        task_list = []
        for dataset_name in dataset_list:
            if (
                dataset_name in INVALID_DATASETS
                or dataset_name in INVALID_SAMPLED_DATASETS
            ):
                continue
            meta_data = benchmark.get_metadata(dataset_name)
            if task_type == "regression":
                if (
                    meta_data["task_type"] == task_type
                    and meta_data["num_instances"] >= num_inst_th
                ):
                    task_list.append(dataset_name)
            else:
                if (
                    meta_data["task_type"] == task_type
                    and meta_data["num_classes"] == temp_classes
                    and meta_data["num_instances"] >= num_inst_th
                ):
                    task_list.append(dataset_name)

        with open(json_file_path, "w") as file:
            json.dump(task_list, file)

    return task_list


def get_task_list_meta_info(
    task_type="classification", n_classes=2, num_inst_th=200, regenerate=False
):
    if task_type not in ["classification", "regression"]:
        raise ValueError("task_type should be 'classification' or 'regression'")

    if task_type == "regression":
        csv_file = f"{task_type}_meta_info_th_{num_inst_th}.csv"
    else:
        csv_file = f"{task_type}_meta_info_{n_classes}_th_{num_inst_th}.csv"
    csv_file_path = os.path.join(DATASET_LIST_DIR, csv_file)

    if os.path.exists(csv_file_path) and not regenerate:
        meta_info_list = []
        with open(csv_file_path, mode="r") as file:
            reader = csv.DictReader(file)
            for row in reader:
                meta_info_list.append(row)
        return meta_info_list

    task_list = get_task_list(task_type, n_classes, num_inst_th, regenerate)
    meta_info_list = []
    for dataset_name in task_list:
        benchmark = LearnwareBenchmark()
        meta_info = benchmark.get_metadata(dataset_name)
        simplified_meta_info = {
            "dataset_name": dataset_name,
            "num_classes": meta_info["num_classes"],
            "num_features": meta_info["num_features"],
            "num_instances": meta_info["num_instances"],
        }
        meta_info_list.append(simplified_meta_info)

    with open(csv_file_path, mode="w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset_name", "num_classes", "num_features", "num_instances"],
        )
        writer.writeheader()
        for meta_info in meta_info_list:
            writer.writerow(meta_info)

    return meta_info_list


##################
# Binary classes #
##################


def get_learnware_and_user_list(n_classes=2, config_name="full_data"):
    if n_classes == 2:
        if config_name == "full_data":
            user_list = binary_user_list_full_data
        elif config_name == "partial_data":
            user_list = binary_user_list_partial_data
        else:
            user_list = binary_user_list

    elif n_classes == 3:
        user_list = three_user_list
    else:
        raise ValueError("n_classes should be 2 or 3")

    learnware_list = [
        dataset
        for dataset in get_task_list(n_classes=n_classes)
        if dataset not in user_list
    ]

    return learnware_list, user_list


binary_user_list = [
    "openml__colic__25",
    "openml__haberman__42",
    "openml__colic__27",
    "openml__profb__3561",
    "openml__credit-approval__29",
    "openml__pc1__3918",
    "openml__pc3__3903",
    "openml__ada_agnostic__3896",
    "openml__ozone-level-8hr__9978",
    "openml__numerai28.6__167120",
    "openml__Bioresponse__9910",
    "openml__MagicTelescope__3954",
    "openml__spambase__43",
    "openml__Internet-Advertisements__167125",
    "openml__pollen__3735",
    "openml__magic__146206",
    "openml__skin-segmentation__9965",
]

binar_user_list_new = ['openml__ilpd__9971', 'openml__profb__3561', 'openml__heart-h__50', 'openml__cylinder-bands__14954', 'openml__blood-transfusion-service-center__10101', 'openml__Census-Income__168340', 'openml__christine__168908', 'openml__pc1__3918', 'openml__ozone-level-8hr__9978', 'openml__APSFailure__168868', 'openml__numerai28.6__167120', 'openml__guillermo__168337', 'openml__Amazon_employee_access__34539']

# binary_user_list_full_data = ['openml__breast-cancer__145799', 'openml__colic__25', 'openml__breast-w__15', 'openml__kc1__3917', 'openml__profb__3561', 'openml__jm1__3904', 'openml__pollen__3735', 'openml__ozone-level-8hr__9978', 'openml__Internet-Advertisements__167125', 'openml__qsar-biodeg__9957']

# binary_user_list_full_data = ['openml__breast-w__15', 'openml__jm1__3904', 'openml__kc1__3917', 'openml__ozone-level-8hr__9978', 'openml__Internet-Advertisements__167125', 'openml__electricity__219', 'openml__kr-vs-kp__3', 'openml__PhishingWebsites__14952', 'openml__tic-tac-toe__49', 'openml__climate-model-simulation-crashes__146819', 'openml__ionosphere__145984']

binary_user_list_full_data = [
    "openml__breast-w__15",
    "openml__jm1__3904",
    "openml__kc1__3917",
    "openml__ozone-level-8hr__9978",
    "openml__Internet-Advertisements__167125",
    "openml__electricity__219",
    "openml__kr-vs-kp__3",
    "openml__PhishingWebsites__14952",
    "openml__profb__3561",
    "openml__climate-model-simulation-crashes__146819",
    "openml__breast-cancer__145799",
    "openml__christine__168908",
]


binary_user_list_partial_data = [
    'openml__dresses-sales__125920',
    'openml__cylinder-bands__14954',
    'openml__blood-transfusion-service-center__10101',
    'openml__pc1__3918',
    'openml__pc3__3903',
    'openml__ozone-level-8hr__9978',
    'openml__madelon__9976',
    'openml__Amazon_employee_access__34539',
    'openml__Click_prediction_small__190408',
    'openml__bank-marketing__14965',
    'openml__APSFailure__168868',
    'openml__numerai28.6__167120',
    'openml__Census-Income__168340'
]

binary_learnware_list = [
    dataset for dataset in get_task_list() if dataset not in binary_user_list
]

three_user_list = ["openml__connect-4__146195"]



#################
# Binary classes across dataloader #
#################

def get_binary_learnware_and_user_list_across_dataloader(config_name="all"):
    from ...benchmarks import LearnwareBenchmark
    
    tabzilla_tasks = get_task_list(n_classes=2)
    talent_tasks = LearnwareBenchmark(dataloader_name="talent").get_binary_classification_dataset_list()
    
    learnware_tasks = tabzilla_tasks
    user_tasks = talent_tasks

    if config_name=="partial_data":
        learnware_tasks = [
            dataset
            for dataset in tabzilla_tasks
            if dataset not in binary_user_list_partial_data
        ]
        user_tasks = [
            "sports_articles_for_objectivity_analysis",
            "PizzaCutter3",
            "Is-this-a-good-customer",
            "Marketing_Campaign",
            "National_Health_and_Nutrition_Health_Survey",
            "seismic+bumps",
            "dis",
            "shill-bidding",
            "company_bankruptcy_prediction",
            "water_quality",
            "mammography",
            "Insurance"
        ]

    print(len(learnware_tasks),len(user_tasks))
    return learnware_tasks, user_tasks


#################
# Multi-classes #
#################


def get_multiclass_list():
    multiclass_dataset_list = [
        "openml__balance-scale__11",
        "openml__car__146821",
        "openml__car-evaluation__146192",
        "openml__page-blocks__30",
        "openml__cmc__23",
        "openml__dna__167140",
        "openml__splice__45",
        "openml__wall-robot-navigation__9960",
        "openml__eye_movements__3897",
        "openml__nursery__9892",
        # "openml__jungle_chess_2pcs_raw_endgame_complete__167119",
        # "openml__connect-4__146195",
        # "openml__jannis__168330",
        # "openml__covertype__7593",
        "openml__analcatdata_authorship__3549",
        "openml__vehicle__53",
        "openml__yeast__145793",
        "openml__eucalyptus__2079",
        "openml__GesturePhaseSegmentationProcessed__14969",
        "openml__synthetic_control__3512",
        "openml__analcatdata_dmft__3560",
        "openml__steel-plates-fault__146817",
        "openml__first-order-theorem-proving__9985",
        "openml__satimage__2074",
        "openml__gas-drift-different-concentrations__9987",
        "openml__gas-drift__9986",
        "openml__segment__146822",
        # "openml__ldpa__9974",
        "openml__MiceProtein__146800",
        "openml__cardiotocography__9979",
        "openml__JapaneseVowels__3510",
        # "openml__volkert__168331",
    ]

    return multiclass_dataset_list


class MultiClassDatasetManager:
    """
    Utility class to query and filter multi-class datasets from a backend loader.
    """
    
    VALID_MODES = ["whole", "filtered", "final_selected"]
    INVALID_DATASETS = [
        "openml__solar-flare__2068",  # training data: Counter({0.0: 848, 1.0: 3, 2.0: 1})
    ]
    
    def __init__(self, dataloader_name="tabzilla"):
        """
        Args:
            dataloader_name (str): Dataset loader name, e.g. "tabzilla".
        """
        self.dataloader_name = dataloader_name
        if dataloader_name == "tabzilla":
            from ...benchmarks.datasets_source.tabzilla import TabzillaLoader
            self._dataloader = TabzillaLoader()
        elif dataloader_name == "talent":
            from ...benchmarks.datasets_source.talent import TalentDataLoader
            self._dataloader = TalentDataLoader()
        self._dataset_cache = {}
    
    def get_multi_class_dataset_list(self, mode="whole", **kwargs):
        """
        Args:
            mode (str): One of "whole", "filtered", or "final_selected".
            **kwargs: Extra filter parameters used in "filtered" mode.

        Returns:
            list: Dataset names that satisfy the selected mode/filter.

        Raises:
            ValueError: If mode is not in VALID_MODES.
        """
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {self.VALID_MODES}")
            
        cache_key = f"{mode}_{str(kwargs)}"
        if cache_key in self._dataset_cache:
            return self._dataset_cache[cache_key]
            
        if mode == "whole":
            result = self._get_whole_dataset_list()
        elif mode == "filtered":
            result = self._get_filtered_dataset_list(**kwargs)
        else:  # final_selected
            result = self._get_final_selected_dataset_list()
            
        self._dataset_cache[cache_key] = result
        return result
        
    def get_meta_data(self, dataset_name_list):
        """
        
        Args:
            dataset_name_list (list): 
            
        Returns:
            pd.DataFrame: DataFrame
        """          
        meta_data_list = []
        for dataset_name in dataset_name_list:
            meta_data = self._dataloader.get_metadata(dataset_name)[0]
            meta_data_list.append(meta_data)
        
        result = pd.DataFrame(meta_data_list)
        return result
    
    
    def _get_whole_dataset_list(self):
        """(>2)"""
        return self._filter_datasets()
    
    def _get_filtered_dataset_list(self, max_num_classes=20, min_num_instances=500, max_num_features=300):
        """
        
        Args:
            max_num_classes (int): 
            min_num_instances (int): 
            max_num_features (int): 
            
        Returns:
            list: 
        """
        if max_num_classes < 3:
            raise ValueError("max_num_classes must be >= 3")
        if min_num_instances < 0:
            raise ValueError("min_num_instances must be >= 0")
        if max_num_features < 1:
            raise ValueError("max_num_features must be >= 1")
            
        return self._filter_datasets(
            max_num_classes=max_num_classes,
            min_num_instances=min_num_instances,
            max_num_features=max_num_features
        )
    
    def _filter_datasets(self, max_num_classes=None, min_num_instances=None, max_num_features=None):
        """
        
        Args:
            max_num_classes (int, optional): 
            min_num_instances (int, optional): 
            max_num_features (int, optional): 
            
        Returns:
            list: 
        """
        filtered_datasets = []
        for dataset_name in self._dataloader.get_dataset_list():
            meta_data = self._dataloader.get_metadata(dataset_name)[0]
            
            if meta_data["num_classes"] <= 2:
                continue
                
            if max_num_classes and meta_data["num_classes"] > max_num_classes:
                continue
                
            if min_num_instances and meta_data["num_instances"] < min_num_instances:
                continue
                
            if max_num_features and meta_data["num_features"] > max_num_features:
                continue
            
            if dataset_name in INVALID_DATASETS:
                continue
                
            filtered_datasets.append(dataset_name)
            
        return filtered_datasets
    
    def _get_final_selected_dataset_list(self):
        """
        
        Returns:
            list: 
        """
        return []
    
    
def check_overlap_between_two_dataset_list(dataset_list1, dataset_list2):
    """
    
    Args:
        dataset_list1 (list): 
        dataset_list2 (list):  
    
    Returns:
        list: 
    """
    overlap_list = [dataset for dataset in dataset_list1 if dataset in dataset_list2]
    return overlap_list


# python -m General_hetero_learnware_main.workflow.utils.dataset_utils
if __name__ == "__main__":
    # manager = MultiClassDatasetManager()
    # dataset_list = manager.get_multi_class_dataset_list(mode="whole")
    # print(len(dataset_list))
    # dataset_list = manager.get_multi_class_dataset_list(mode="filtered")
    # print(len(dataset_list))
    
    learnware_tasks, user_tasks = get_binary_learnware_and_user_list_across_dataloader()
    print(len(learnware_tasks))
    print(len(user_tasks))
    
    print("learnware_tasks: ", learnware_tasks)
    print("user_tasks: ", user_tasks)
    
    overlap_list = check_overlap_between_two_dataset_list(learnware_tasks, user_tasks)
    print("overlap_list: ", overlap_list)
    
    
