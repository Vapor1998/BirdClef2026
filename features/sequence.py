import numpy as np
from config import N_WINDOWS


def seq_features_1d(v):

    x = v.reshape(-1, N_WINDOWS)

    prev_v = np.concatenate(
        [x[:, :1], x[:, :-1]],
        axis=1
    ).reshape(-1)

    next_v = np.concatenate(
        [x[:, 1:], x[:, -1:]],
        axis=1
    ).reshape(-1)

    mean_v = np.repeat(x.mean(axis=1), N_WINDOWS)
    max_v = np.repeat(x.max(axis=1), N_WINDOWS)
    std_v = np.repeat(x.std(axis=1), N_WINDOWS)

    return prev_v, next_v, mean_v, max_v, std_v