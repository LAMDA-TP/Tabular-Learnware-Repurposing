import random
from typing import List

import numpy as np
import sys


def MEDP_binaryclass(v_predict: np.ndarray, v_true: np.ndarray, maxgen: int):
    """Selective ensemble for binary classification model

    Parameters
    ----------
    v_predict : np.ndarray
        - The output of models on validation set.
        - The dimension is (number of instances, number of models).
    v_true : np.ndarray
        - The ground truth of validation set.
        - The dimension is (number of instances, 1).
    maxgen : int
        - The maximum number of iteration rounds.

    Returns
    -------
    np.ndarray
        Binary one-dimensional vector, 1 indicates that the corresponding model is selected.
    """
    try:
        import geatpy as ea
    except ModuleNotFoundError:
        raise ModuleNotFoundError(
            "EnsemblePruningReuser is not available because 'geatpy' is not installed! Please install it manually (only support python_version<3.11)."
        )

    model_num = v_predict.shape[1]
    v_predict[v_predict == 0.0] = -1
    v_true[v_true == 0.0] = -1

    @ea.Problem.single
    def evalVars(Vars):
        while Vars.sum() <= 1:
            for i in range(0, model_num):
                if random.random() < 1 / model_num:
                    Vars[i] = 1 if Vars[i] == 0 else 0

        vars_idxs = np.where(Vars == 1)[0].tolist()
        margin = v_predict[:, vars_idxs].mean(axis=1).reshape(-1, 1) * v_true
        mean_margin = np.mean(margin)
        f1 = [[100000]] if mean_margin <= 0 else [[np.std(margin) / (mean_margin)]]
        error_v = (margin < 0).sum() + (margin == 0).sum() * 0.5

        f2 = [[error_v]]
        f3 = [[Vars.sum()]]
        ObjV = np.hstack([f1, f2, f3])

        return ObjV

    npop = model_num
    Prophet = np.zeros((npop, model_num), dtype=np.int32)
    minf1, minf2, minf1forf2 = sys.maxsize, sys.maxsize, sys.maxsize
    minf1index, minf2index = 0, 0
    problem = ea.Problem(
        name="moea quick start",
        M=3,
        maxormins=[1, 1, 1],
        Dim=model_num,
        varTypes=[1] * model_num,
        lb=[0] * model_num,
        ub=[1] * model_num,
        evalVars=evalVars,
    )

    for indi in range(0, model_num):
        Prophet[indi, indi] = 1
        objv = evalVars(Prophet[indi])
        if objv[0][0] < minf1 and objv[0][1] < minf1forf2:
            minf1 = objv[0][0]
            minf1index = indi
            minf1forf2 = objv[0][1]
        if objv[0][1] < minf2:
            minf2 = objv[0][1]
            minf2index = indi

    truePro = np.zeros((10, model_num), dtype=np.int32)
    truePro[0] = Prophet[minf1index]
    truePro[1] = Prophet[minf2index]
    for i in range(2, len(truePro)):
        truePro[i, random.randint(0, model_num - 1)] = 1

    # Choose MOEA such as: moea_NSGA3_templet  moea_MOEAD_templet to optimize.
    algorithm = ea.moea_NSGA3_templet(
        problem, ea.Population(Encoding="BG", NIND=npop), MAXGEN=maxgen, logTras=0
    )

    # Solve
    min_erroe_v, choose_size, min_md = sys.maxsize, sys.maxsize, sys.maxsize
    res = ea.optimize(
        algorithm,
        verbose=True,
        drawing=0,
        outputMsg=False,
        drawLog=False,
        saveFlag=False,
        prophet=truePro,
    )

    for pop in range(0, int(res["Vars"].size / model_num)):
        print(f"min_erroe_v: {min_erroe_v}, res[ObjV][pop][1]: {res['ObjV'][pop][1]}")
        if min_erroe_v > res["ObjV"][pop][1]:
            min_erroe_v = res["ObjV"][pop][1]
            bst_pop = pop
            choose_size = res["ObjV"][pop][2]
            min_md = res["ObjV"][pop][0]

        print(f"choose_size: {choose_size}, res[ObjV][pop][2]: {res['ObjV'][pop][2]}")
        if min_erroe_v == res["ObjV"][pop][1] and choose_size > res["ObjV"][pop][2]:
            choose_size = res["ObjV"][pop][2]
            bst_pop = pop

    v_predict[v_predict == -1.0] = 0
    v_true[v_true == -1.0] = 0

    return res["Vars"][bst_pop]


def MEDP_multiclass(v_predict: np.ndarray, v_true: np.ndarray, maxgen: int):
    """Selective ensemble for multi-classification model

    Parameters
    ----------
    v_predict : np.ndarray
        - The output of models on validation set.
        - The dimension is (number of instances, number of models).
    v_true : np.ndarray
        - The ground truth of validation set.
        - The dimension is (number of instances, 1).
    maxgen : int
        - The maximum number of iteration rounds.

    Returns
    -------
    np.ndarray
        Binary one-dimensional vector, 1 indicates that the corresponding model is selected.
    """
    try:
        import geatpy as ea
    except ModuleNotFoundError:
        raise ModuleNotFoundError(
            "EnsemblePruningReuser is not available because 'geatpy' is not installed! Please install it manually (only support python_version<3.11)."
        )

    model_num = v_predict.shape[1]

    def find_top_two_freq(row):
        total = len(row)
        bincount = np.bincount(row)
        top1 = bincount.argmax()
        freq1 = bincount[top1]

        bincount[top1] = 0
        top2 = -1 if freq1 == total else bincount.argmax()
        freq2 = 0 if freq1 == total else bincount[top2]

        return top1, freq1, top2, freq2

    @ea.Problem.single
    def evalVars(Vars):
        while Vars.sum() <= 1:
            for i in range(0, model_num):
                if random.random() < 1 / model_num:
                    Vars[i] = 1 if Vars[i] == 0 else 0

        # Extract the subscript whose vars value is 1
        idx = np.where(Vars == 1)[0]
        select = v_predict[:, idx]
        result = np.apply_along_axis(lambda x: find_top_two_freq(x), axis=1, arr=select)

        v_true_count = (select == v_true.reshape(-1, 1)).sum(axis=1)
        error_v = (result[:, 0] != v_true.reshape(-1)).sum()
        margin = result[:, 1] - result[:, 3]
        margin[result[:, 0] != v_true.reshape(-1)] = (v_true_count - result[:, 1])[
            result[:, 0] != v_true.reshape(-1)
        ]

        margin = margin / Vars.sum()
        mean_margin = np.mean(margin)
        f1 = [[100000]] if mean_margin <= 0 else [[np.std(margin) / (mean_margin)]]
        f2 = [[error_v]]
        f3 = [[Vars.sum()]]
        ObjV = np.hstack([f1, f2, f3])

        return ObjV

    npop = model_num
    Prophet = np.zeros((npop, model_num), dtype=np.int32)
    minf1, minf2, minf1forf2 = sys.maxsize, sys.maxsize, sys.maxsize
    minf1index, minf2index = 0, 0
    problem = ea.Problem(
        name="moea quick start",
        M=3,
        maxormins=[1, 1, 1],
        Dim=model_num,
        varTypes=[1] * model_num,
        lb=[0] * model_num,
        ub=[1] * model_num,
        evalVars=evalVars,
    )

    for indi in range(0, model_num):
        Prophet[indi, indi] = 1
        objv = evalVars(Prophet[indi])
        if objv[0][0] < minf1 and objv[0][1] < minf1forf2:
            minf1 = objv[0][0]
            minf1index = indi
            minf1forf2 = objv[0][1]
        if objv[0][1] < minf2:
            minf2 = objv[0][1]
            minf2index = indi

    truePro = np.zeros((10, model_num), dtype=np.int32)
    truePro[0] = Prophet[minf1index]
    truePro[1] = Prophet[minf2index]
    for i in range(2, len(truePro)):
        truePro[i, random.randint(0, model_num - 1)] = 1

    # Choose MOEA such as: moea_NSGA3_templet  moea_MOEAD_templet to optimize.
    algorithm = ea.moea_NSGA2_templet(
        problem, ea.Population(Encoding="BG", NIND=npop), MAXGEN=maxgen, logTras=0
    )

    # Solve
    min_erroe_v, choose_size, min_md = sys.maxsize, sys.maxsize, sys.maxsize
    res = ea.optimize(
        algorithm,
        verbose=True,
        drawing=0,
        outputMsg=False,
        drawLog=False,
        saveFlag=False,
        prophet=truePro,
    )
    for pop in range(0, int(res["Vars"].size / model_num)):
        if min_erroe_v > res["ObjV"][pop][1]:
            min_erroe_v = res["ObjV"][pop][1]
            bst_pop = pop
            choose_size = res["ObjV"][pop][2]
            min_md = res["ObjV"][pop][0]

        if min_erroe_v == res["ObjV"][pop][1] and choose_size > res["ObjV"][pop][2]:
            choose_size = res["ObjV"][pop][2]
            bst_pop = pop

    return res["Vars"][bst_pop]
