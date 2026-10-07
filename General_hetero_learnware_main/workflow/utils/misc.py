import numpy as np


def format_performance(performance):
    return f"{performance*100:.2f}"


def get_mean_std(arr):
    mean, std = np.mean(arr), np.std(arr)
    mean, std = format_performance(mean), format_performance(std)
    return (mean, std)
