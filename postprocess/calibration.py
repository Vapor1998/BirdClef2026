import numpy as np
import torch


def file_level_confidence_scale(preds, n_windows=12, top_k=2):

    N, C = preds.shape

    view = preds.reshape(-1, n_windows, C)

    sorted_view = np.sort(view, axis=1)

    top_k_mean = sorted_view[:, -top_k:, :].mean(
        axis=1,
        keepdims=True
    )

    scaled = view * top_k_mean

    return scaled.reshape(N, C)


def rank_aware_scaling(scores, n_windows=12, power=0.5):

    N, C = scores.shape

    view = scores.reshape(-1, n_windows, C)

    file_max = view.max(axis=1, keepdims=True)

    scale = np.power(file_max, power)

    scaled = view * scale

    return scaled.reshape(N, C)


def optimize_per_class_thresholds(
    oof_scores,
    y_true,
    thresholds=[0.3, 0.4, 0.5, 0.6]
):

    n_classes = oof_scores.shape[1]

    best_thresholds = np.zeros(n_classes)

    for c in range(n_classes):

        y = y_true[:, c]
        s = oof_scores[:, c]

        best_t = 0.5
        best_f1 = -1

        for t in thresholds:

            pred = (s > t).astype(int)

            tp = ((pred == 1) & (y == 1)).sum()
            fp = ((pred == 1) & (y == 0)).sum()
            fn = ((pred == 0) & (y == 1)).sum()

            if tp == 0:
                continue

            p = tp / (tp + fp + 1e-8)
            r = tp / (tp + fn + 1e-8)

            f1 = 2 * p * r / (p + r + 1e-8)

            if f1 > best_f1:
                best_f1 = f1
                best_t = t

        best_thresholds[c] = best_t

    return best_thresholds


def apply_per_class_thresholds(scores, thresholds):

    scaled = scores.copy()

    for c in range(scores.shape[1]):

        t = thresholds[c]

        above = scores[:, c] > t

        scaled[above, c] = (
            0.5 + 0.5 *
            (scores[above, c] - t) /
            (1 - t + 1e-8)
        )

        scaled[~above, c] = (
            0.5 *
            scores[~above, c] /
            (t + 1e-8)
        )

    return np.clip(scaled, 0, 1)