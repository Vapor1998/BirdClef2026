# ==========================================
# FILE: metrics/logging.py
# ==========================================

import json
import time
import numpy as np
import torch

from config import CFG, LOGS, N_WINDOWS
from data.loader import N_CLASSES, N_WINDOWS, FNAME_RE

# --------------------------------------------------
# SAVE LOG FILE
# --------------------------------------------------

def save_experiment_logs(
    wall_start,
    ensemble_weight_proto,
    thresholds
):

    wall_time = time.time() - wall_start

    LOGS["wall_time_seconds"] = wall_time
    LOGS["temperature"] = CFG["temperature"]
    LOGS["ensemble_weight_proto"] = ensemble_weight_proto
    LOGS["n_classes"] = N_CLASSES
    LOGS["n_windows"] = N_WINDOWS

    LOGS["cfg_proto_ssm"] = CFG["proto_ssm"]

    LOGS["cfg_proto_ssm_train"] = {

        k: v

        for k, v in
        CFG["proto_ssm_train"].items()

        if not isinstance(
            v,
            (np.ndarray,)
        )
    }

    LOGS["v17_improvements"] = [

        "cross_attention",
        "mixup",
        "focal_loss",
        "tta",
        "temperature_scaling",
        "rank_aware_scaling",
        "delta_shift_smooth",
        "per_class_thresholds"

    ]

    LOGS["per_class_thresholds"] = (
        thresholds.tolist()
    )

    try:

        with open(
            "training_logs.json",
            "w"
        ) as f:

            json.dump(
                LOGS,
                f,
                indent=2,
                default=str
            )

        print(
            "Saved training_logs.json"
        )

    except Exception as e:

        print(
            f"Warning: {e}"
        )

    return wall_time


# --------------------------------------------------
# TRAIN SUMMARY
# --------------------------------------------------

def print_train_summary(
    model,
    wall_time,
    train_history,
    probe_models,
    submission,
    ensemble_weight_proto
):

    print(
        "=== TRAIN SUMMARY ==="
    )

    print(
        f"Parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        f"Wall time: "
        f"{wall_time:.1f}s"
    )

    print(
        f"Ensemble weight: "
        f"{ensemble_weight_proto:.2f}"
    )

    if train_history is not None:

        if "train_loss" in train_history:

            print(
                f"Final train loss: "
                f"{train_history['train_loss'][-1]:.4f}"
            )

        if "val_loss" in train_history:

            print(
                f"Best val loss: "
                f"{min(train_history['val_loss']):.4f}"
            )

    print(
        f"MLP probes: "
        f"{len(probe_models)}"
    )

    if submission is not None:

        print(
            "\nSubmission stats:"
        )

        print(
            submission
            .iloc[:, 1:]
            .stack()
            .describe()
        )

    with torch.no_grad():

        alphas = torch.sigmoid(
            model.fusion_alpha
        ).cpu().numpy()

        print(
            "\nFusion alpha mean:",
            alphas.mean()
        )


# --------------------------------------------------
# SUBMIT SUMMARY
# --------------------------------------------------

def print_submit_summary(
    model,
    wall_time,
    ensemble_weight_proto
):

    print(
        "Submit mode completed."
    )

    print(
        f"Parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        f"Wall time: "
        f"{wall_time:.1f}s"
    )

    print(
        f"Ensemble weight: "
        f"{ensemble_weight_proto:.2f}"
    )