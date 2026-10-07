import joblib
import os
import json
import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error
from lightgbm import LGBMClassifier, LGBMRegressor
from copy import deepcopy

from .talent_lightgbm.model.utils import (
    get_classical_args,
    set_seeds,
    merge_sampled_parameters,
    sample_parameters
)

def train_lgb_default_model(X_train, y_train, X_val, y_val, task_type, save_path=None, regenerate=False, random_seed=0):
    """
    If a model exists at save_path, it is loaded and returned. Otherwise, trains a new LightGBM model.
    """
    # ref talent train_model_classical

    # Load model if exists
    if save_path is not None and os.path.exists(save_path) and not regenerate:
        return joblib.load(save_path)
    
    args,default_para,opt_space = get_classical_args()

    # print(args)
    set_seeds(random_seed)
    model_config = args.config['model']
    model_config['verbose'] = -1
    
    if task_type=="regression":
        model = LGBMRegressor(**model_config,random_state=random_seed)
    else:
        model = LGBMClassifier(**model_config,random_state=random_seed)

    fit_config = deepcopy(args.config['fit'])
    fit_config['eval_set'] = [(X_val, y_val)]
    model.fit(X_train, y_train,**fit_config)

    # Save model if a path is provided
    if save_path is not None:
        joblib.dump(model, save_path)

    return model

def train_lgb_tuned_model(X_train, y_train, X_val, y_val, task_type, save_path=None, regenerate=False, random_seed=0):
    """
    If a model exists at save_path, it is loaded and returned. Otherwise, trains a new LightGBM model.
    """
    # Load model if exists
    if save_path is not None and os.path.exists(save_path) and not regenerate:
        return joblib.load(save_path)
    
    set_seeds(random_seed)
    
    args,default_para,opt_space = get_classical_args()
    
    import optuna
    import optuna.samplers
    import optuna.trial
    
    def get_model(config, random_seed):
        model_config = deepcopy(config['model'])
        model_config['verbose'] = -1
        if task_type=="regression":
            return LGBMRegressor(**model_config, random_state=random_seed)
        else:
            return LGBMClassifier(**model_config, random_state=random_seed)
    
    def objective(trial):
        config = {}
        merge_sampled_parameters(
            config, sample_parameters(trial, opt_space[args.model_type], config)
        )    
        trial_configs.append(config)
        
        try:
            model = get_model(config, random_seed)
            
            fit_config = deepcopy(config['fit'])
            if 'n_bins' in fit_config:
                fit_config.pop('n_bins')
            fit_config['eval_set'] = [(X_val, y_val)]
            
            model.fit(X_train, y_train, **fit_config)
            
            y_val_pred = model.predict(X_val)
            if task_type == "regression":
                return np.sqrt(mean_squared_error(y_val, y_val_pred))
            else:
                return accuracy_score(y_val, y_val_pred)
                
        except Exception as e:
            print(f"Trial failed: {e}")
            return 1e9 if task_type=='regression' else 0.0

    direction = 'minimize' if task_type == 'regression' else 'maximize'
    
    if task_type == 'regression':
        for key in opt_space[args.model_type]['model'].keys():
            if 'dropout' in key and '?' not in opt_space[args.model_type]['model'][key][0]:
                opt_space[args.model_type]['model'][key][0] = '?'+ opt_space[args.model_type]['model'][key][0]
                opt_space[args.model_type]['model'][key].insert(1, 0.0)

    trial_configs = []
    study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=random_seed),
        )        
    study.optimize(
        objective,
        **{'n_trials': args.n_trials},
        show_progress_bar=True,
    ) 

    best_trial_id = study.best_trial.number
    best_config = trial_configs[best_trial_id]
    print('Best Hyper-Parameters:', best_config)
    
    final_model = get_model(best_config, random_seed)
    fit_config = deepcopy(best_config['fit'])
    if 'n_bins' in fit_config:
        fit_config.pop('n_bins')
    fit_config['eval_set'] = [(X_val, y_val)]
    
    final_model.fit(X_train, y_train, **fit_config)

    if save_path is not None:
        joblib.dump(final_model, save_path)

    return final_model