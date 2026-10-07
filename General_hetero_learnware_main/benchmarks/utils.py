import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from loguru import logger
import json
from collections import Counter
import unittest
from tqdm import tqdm

def sample_labeled_data(task_type, X_train, y_train, n_samples=10, random_state=0):
    if task_type == "classification":
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=n_samples, random_state=random_state
        )
        for train_index, _ in sss.split(X_train, y_train):
            selected_idx = train_index
    elif task_type == "regression":
        num_buckets = min(10, n_samples)
        y_binned = pd.qcut(y_train, q=num_buckets, labels=False, duplicates="drop")

        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=n_samples, random_state=random_state
        )
        try:
            for train_index, _ in sss.split(X_train, y_binned):
                selected_idx = train_index
        except ValueError as e:
            rng = np.random.default_rng(random_state)
            selected_idx = rng.choice(X_train.shape[0], n_samples, replace=False)
            logger.warning(
                f"Stratified sampling failed, error: {e}. Fallback to random sampling."
            )
    sample_res = {
        "X_train": X_train[selected_idx],
        "y_train": y_train[selected_idx],
        "selected_idx": selected_idx,
    }
    return sample_res


class MultiClassDatasetProcessor:
    def __init__(self, dataloader_name="tabzilla", class_ratio_coefficient=4):
        """
        Args:
            dataloader_name: Dataset backend name.
            class_ratio_coefficient: Ratio coefficient for class-merge heuristics.
        """
        self.dataloader_name = dataloader_name
        self.class_ratio_coefficient = class_ratio_coefficient
        if dataloader_name == "tabzilla":
            from .datasets_source.tabzilla import TabzillaLoader
            self.dataset_loader = TabzillaLoader()
        elif dataloader_name == "talent":
            from .datasets_source.talent import TalentDataLoader
            self.dataset_loader = TalentDataLoader()
        
        self.dataset_info = {}
        self.dataset_list = self.dataset_loader.get_dataset_list()
        
    def get_dataset_list(self):
        return self.dataset_list
    
    def get_multi_class_dataset_list(self):
        """Return all datasets with more than two classes."""
        multi_class_datasets = []
        for dataset_name in self.dataset_list:
            if self.is_multi_classification(dataset_name):
                multi_class_datasets.append(dataset_name)
        return multi_class_datasets
    
    def is_multi_classification(self, dataset_name):
        """Check whether a dataset is multi-class (>2 classes)."""
        metadata = self.dataset_loader.get_metadata(dataset_name)[0]
        return metadata["num_classes"] > 2
    
    def _process_dataset(self, dataset_name):
        """Generate and cache class-mapping metadata for a dataset."""
        if not self.is_multi_classification(dataset_name):
            class_info = self._analyze_dataset(dataset_name)
            class_mapping = {label: label for label in class_info['original_classes']}
            self.dataset_info[dataset_name] = {
                'original_info': class_info,
                'class_mapping': class_mapping,
            }
            return self.dataset_info[dataset_name]

        class_info = self._analyze_dataset(dataset_name)
        class_mapping = self._get_merged_classes(class_info)
        
        unique_target_classes = sorted(set(class_mapping.values()))
        final_mapping = {old: new for new, old in enumerate(unique_target_classes)}
        
        combined_mapping = {old: final_mapping[target] 
                          for old, target in class_mapping.items()}
        
        self.dataset_info[dataset_name] = {
            'original_info': class_info,
            'class_mapping': combined_mapping,
            'merge_mapping': class_mapping,
        }
        
        return self.dataset_info[dataset_name]
    
    def get_data(self, dataset_name):
        if self.dataloader_name == "tabzilla":
            data = self.dataset_loader.get_split_dataset(dataset_name)
        elif self.dataloader_name == "talent":
            data = self.dataset_loader.get_preprocessed_dataset(dataset_name)
        return data
    
    def transform_data(self, data_info: dict):
        self._process_dataset(data_info['task_name'])
        
        class_mapping= self.dataset_info[data_info['task_name']]['class_mapping']
        transformed_data_info = data_info.copy()
        for key in ['y', 'y_train', 'y_val', 'y_test', 'y_train_whole']:
            if key in transformed_data_info:
                transformed_data_info[key] = np.array([class_mapping[label] for label in transformed_data_info[key]])
        return transformed_data_info
    
    def _analyze_dataset(self, dataset_name):
        """Analyze class counts and class ratios for a dataset."""
        if self.dataloader_name == "tabzilla":
            dataset_info = self.dataset_loader.get_split_dataset(dataset_name)
        elif self.dataloader_name == "talent":
            dataset_info = self.dataset_loader.get_preprocessed_dataset(dataset_name)
        y = dataset_info["y"]
        class_counts = Counter(y)
        total_samples = len(y)
        
        class_info = {
            'original_classes': sorted(list(class_counts.keys())),
            'class_counts': class_counts,
            'total_samples': total_samples,
            'class_ratios': {k: v/total_samples for k, v in class_counts.items()}
        }
        
        return class_info
    
    def _get_merged_classes(self, class_info):
        """Merge classes to at most three anchors while keeping class balance."""
        original_classes = class_info['original_classes']
        class_ratios = class_info['class_ratios']
        num_classes = len(original_classes)

        if num_classes <= 3:
            return {label: label for label in original_classes}

        classes_by_ratio_desc = sorted(
            original_classes, key=lambda x: class_ratios[x], reverse=True
        )
        anchors = classes_by_ratio_desc[:3]

        group_sum = {a: class_ratios[a] for a in anchors}
        class_mapping = {label: label for label in original_classes}

        remaining = [c for c in original_classes if c not in anchors]
        for cls in sorted(remaining, key=lambda x: class_ratios[x]):
            target_anchor = min(group_sum, key=group_sum.get)
            class_mapping[cls] = target_anchor
            group_sum[target_anchor] += class_ratios[cls]

        return class_mapping
    
    def get_meta_data(self, dataset_name):
        data_info=self.get_data(dataset_name)
        transformed_data_info=self.transform_data(data_info)
        X=transformed_data_info["X"]
        y=transformed_data_info["y"]
        num_classes=len(set(y))
        num_instances=X.shape[0]
        num_features=X.shape[1]
        class_counts=Counter(y)
        class_ratios={k: round(v/num_instances, 2) for k, v in class_counts.items()}
        return {
            "num_classes": num_classes,
            "num_instances": num_instances,
            "num_features": num_features,
            "class_counts": class_counts,
            "class_ratios": class_ratios,
        }
    
    
class TestMultiClassDatasetManager(unittest.TestCase):
    def setUp(self):
        self.processor = MultiClassDatasetProcessor(dataloader_name="tabzilla")
        self.dataset_list = self.processor.get_multi_class_dataset_list()
        print(f"Length of dataset_list: {len(self.dataset_list)}")
        
    def test_process_dataset(self):
        for dataset_name in tqdm(self.dataset_list[:10]):
            info = self.processor.process_dataset(dataset_name)
            original_data = self.processor.get_data(dataset_name)
            processed_data = self.processor.transform_data(original_data)
            
            original_y = original_data["y"]
            processed_y = processed_data["y"]
            
            original_y_counts = Counter(original_y)
            processed_y_counts = Counter(processed_y)
            
            print("Dataset:", dataset_name)
            print("Original class distribution:")
            for label, count in sorted(original_y_counts.items()):
                ratio = count / len(original_y)
                print(f"  class {label}: count={count}, ratio={ratio:.4f}")
            
            print("\nProcessed class distribution:")
            for label, count in sorted(processed_y_counts.items()):
                if count > 0:
                    ratio = count / len(processed_y)
                    print(f"  class {label}: count={count}, ratio={ratio:.4f}")
            
            print("\nClass mapping:")
            merge_count = 0
            for old_label, new_label in sorted(info['merge_mapping'].items()):
                if old_label != new_label:
                    print(f"  class {old_label} -> class {new_label}")
                    merge_count += 1
            
            if merge_count == 0:
                print("  no class merge happened")
            
            print("-" * 100)
            
    def test_get_meta_data(self):
        from ..workflow.utils.dataset_utils import MultiClassDatasetManager
        
        manager = MultiClassDatasetManager()
        dataset_list = manager.get_multi_class_dataset_list(mode="filtered")
        
        all_meta_data = []
        for dataset_name in tqdm(dataset_list):
            meta_data = self.processor.get_meta_data(dataset_name)
            print(f"Dataset: {dataset_name}")
            print(f"  Number of classes: {meta_data['num_classes']}")
            print(f"  Number of instances: {meta_data['num_instances']}")
            print(f"  Number of features: {meta_data['num_features']}")
            
            if meta_data['num_classes'] == 1:
                logger.warning(f"Dataset {dataset_name} has only one class!")
                
            print("  Class distribution:")
            for label, count in sorted(meta_data['class_counts'].items()):
                ratio = meta_data['class_ratios'][label]
                print(f"    class {label}: count={count}, ratio={ratio:.2f}")
            print("-" * 100)
            
            dataset_info = {
                'Dataset Name': dataset_name,
                'Number of Classes': meta_data['num_classes'],
                'Number of Instances': meta_data['num_instances'],
                'Number of Features': meta_data['num_features'],
                'Class Counts': meta_data['class_counts'],
                'Class Distribution': meta_data['class_ratios']
            }
            all_meta_data.append(dataset_info)
        
        df = pd.DataFrame(all_meta_data)
        
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(current_dir, 'datasets_meta_info.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"\nSaved dataset metadata CSV to: {csv_path}")

# python -m General_hetero_learnware_main.benchmarks.utils            
if __name__ == "__main__":
    suite = unittest.TestSuite()
    # suite.addTest(TestMultiClassDatasetManager("test_get_multi_class_dataset_list"))
    # suite.addTest(TestMultiClassDatasetManager("test_process_dataset"))
    suite.addTest(TestMultiClassDatasetManager("test_get_meta_data"))
    unittest.TextTestRunner().run(suite)
