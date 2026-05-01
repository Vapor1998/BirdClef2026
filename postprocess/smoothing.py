import numpy as np
from config import N_WINDOWS


def smooth_cols_fixed12(scores, cols, alpha=0.35):

    if alpha <= 0 or len(cols) == 0:
        return scores.copy()

    s = scores.copy()

    view = s.reshape(-1, N_WINDOWS, s.shape[1])

    x = view[:, :, cols]

    prev_x = np.concatenate(
        [x[:, :1, :], x[:, :-1, :]],
        axis=1
    )

    next_x = np.concatenate(
        [x[:, 1:, :], x[:, -1:, :]],
        axis=1
    )

    view[:, :, cols] = (
        (1 - alpha) * x +
        0.5 * alpha * (prev_x + next_x)
    )

    return s


def smooth_events_fixed12(scores, cols, alpha=0.15):

    if alpha <= 0 or len(cols) == 0:
        return scores.copy()

    s = scores.copy()

    view = s.reshape(-1, N_WINDOWS, s.shape[1])

    x = view[:, :, cols]

    prev_x = np.concatenate(
        [x[:, :1, :], x[:, :-1, :]],
        axis=1
    )

    next_x = np.concatenate(
        [x[:, 1:, :], x[:, -1:, :]],
        axis=1
    )

    local_max = np.maximum(
        x,
        np.maximum(prev_x, next_x)
    )

    view[:, :, cols] = (
        (1 - alpha) * x +
        alpha * local_max
    )

    return s


def delta_shift_smooth(scores, n_windows=12, alpha=0.15):

    N, C = scores.shape

    view = scores.reshape(-1, n_windows, C)

    prev_view = np.concatenate(
        [view[:, :1, :], view[:, :-1, :]],
        axis=1
    )

    next_view = np.concatenate(
        [view[:, 1:, :], view[:, -1:, :]],
        axis=1
    )

    smoothed = (
        (1 - alpha) * view +
        0.5 * alpha * (prev_view + next_view)
    )

    return smoothed.reshape(N, C)