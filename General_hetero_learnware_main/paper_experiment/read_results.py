import os
import pandas as pd
import numpy as np

from .config import RES_DIR

class ResultsReader:
    def __init__(self,method,version=None,partial_sample=False):
        if method not in ['tabpfn','lgb','linear']:
            raise ValueError(f"Invalid method: {self.method}")
        self.method = method

        if self.method == 'tabpfn':
            if version not in ['basic','best_maxtime=30','best_maxtime=200']:
                raise ValueError(f"Invalid version: {version} for tabpfn")
            self.version = version

        elif self.method == 'lgb':
            if version not in ['default','tuned','original']:
                raise ValueError(f"Invalid version: {version} for lgb")
            self.version = version

        self.partial_sample = partial_sample

        if self.method == 'tabpfn':
            self.results_dir = os.path.join(RES_DIR, f"res_tabpfn/{version}")
        elif self.method == 'lgb':
            self.results_dir = os.path.join(RES_DIR, f"res_lgb/{version}")
        elif self.method == 'linear':
            self.results_dir = os.path.join(RES_DIR, "res_linear")
        if partial_sample:
            self.results_dir = os.path.join(self.results_dir, "partial_sample=100")
        else:
            self.results_dir = os.path.join(self.results_dir, "full_sample")


    def read_results(self, dataset,random_seed):
        """ baseline """
        results_path = os.path.join(self.results_dir, f"{dataset}/repeat_idx={random_seed}.npy")
        if not os.path.exists(results_path):
            raise FileNotFoundError(f"File not found: {results_path}")
        print(results_path)
        result = np.load(results_path)
        return result
    
# python -m General_hetero_learnware_main.paper_experiment.read_results
if __name__ == "__main__":
    from ..benchmarks import LearnwareBenchmark
    
    benchmark = LearnwareBenchmark(dataloader_name="talent")
    user_task_name = 'Pima_Indians_Diabetes_Database'
    data_info = benchmark.get_data(user_task_name)
    X_test, y_test = data_info['X_test'], data_info['y_test']
    
    reader = ResultsReader(method='tabpfn',version='basic',partial_sample=True)
    results = []
    for i in range(5):
        result = reader.read_results(user_task_name,random_seed=i)
        labels=np.argmax(result,axis=1)
        performance = np.sum(labels==y_test)/len(y_test)
        results.append(performance)
    print(np.mean(results))
    



