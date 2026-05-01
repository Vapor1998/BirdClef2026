# ==========================================
# FILE: training/train_residual_ssm.py
# ==========================================

import time
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split

from config import CFG, DEVICE, LOGS, N_WINDOWS
from data.loader import N_CLASSES
from models.residual_ssm import ResidualSSM
from priors.tables import fuse_scores_with_tables
from features.class_features import build_class_features
from training.train_protossm import reshape_to_files


# --------------------------------------------------
# BUILD FIRST PASS ENSEMBLE
# --------------------------------------------------

def build_first_pass_scores(
    model,
    probe_models,
    emb_files,
    logits_files,
    site_ids_all,
    hours_all,
    emb_full,
    scores_full_raw,
    meta_full,
    Z_FULL,
    final_prior_tables,
    ensemble_weight
):

    model.eval()

    with torch.no_grad():

        proto_out, _, _ = model(
            torch.tensor(emb_files, dtype=torch.float32),
            torch.tensor(logits_files, dtype=torch.float32),
            site_ids=torch.tensor(site_ids_all, dtype=torch.long),
            hours=torch.tensor(hours_all, dtype=torch.long)
        )

    proto_scores = proto_out.cpu().numpy()

    base_scores, prior_scores = fuse_scores_with_tables(
        scores_full_raw,
        sites=meta_full["site"].to_numpy(),
        hours=meta_full["hour_utc"].to_numpy(),
        tables=final_prior_tables
    )

    mlp_scores_flat = base_scores.copy()

    alpha = float(
        CFG["frozen_best_probe"]["alpha"]
    )

    for cls_idx, clf in probe_models.items():

        X_cls = build_class_features(
            Z_FULL,
            raw_col=scores_full_raw[:, cls_idx],
            prior_col=prior_scores[:, cls_idx],
            base_col=base_scores[:, cls_idx]
        )

        if hasattr(clf, "predict_proba"):

            prob = clf.predict_proba(X_cls)[:, 1]

            pred = np.log(prob + 1e-7) - np.log(
                1 - prob + 1e-7
            )

        else:

            pred = clf.decision_function(X_cls)

        mlp_scores_flat[:, cls_idx] = (
            (1 - alpha) *
            base_scores[:, cls_idx] +
            alpha * pred
        )

    mlp_scores_files, _ = reshape_to_files(
        mlp_scores_flat,
        meta_full
    )

    first_pass = (
        ensemble_weight * proto_scores +
        (1 - ensemble_weight) *
        mlp_scores_files
    ).astype(np.float32)

    return first_pass


# --------------------------------------------------
# TRAIN RESIDUAL SSM
# --------------------------------------------------

def train_residual_ssm(
    model,
    probe_models,
    emb_files,
    logits_files,
    labels_files,
    site_ids_all,
    hours_all,
    emb_full,
    scores_full_raw,
    meta_full,
    Z_FULL,
    final_prior_tables,
    wall_start_time,
    ensemble_weight=0.5
):

    wall_min = (
        time.time() - wall_start_time
    ) / 60.0

    print(f"Wall time: {wall_min:.1f} min")

    if wall_min >= 4.0:

        print("Skipped ResidualSSM.")

        LOGS["residual_ssm"] = {
            "skipped": True,
            "wall_min": wall_min
        }

        return None, 0.0

    print("Training ResidualSSM...")

    # ------------------------------------
    # First pass predictions
    # ------------------------------------

    first_pass = build_first_pass_scores(
        model,
        probe_models,
        emb_files,
        logits_files,
        site_ids_all,
        hours_all,
        emb_full,
        scores_full_raw,
        meta_full,
        Z_FULL,
        final_prior_tables,
        ensemble_weight
    )

    probs = 1.0 / (
        1.0 + np.exp(-first_pass)
    )

    residuals = (
        labels_files.astype(np.float32) -
        probs
    )

    # ------------------------------------
    # Split train / val
    # ------------------------------------

    n_files = len(emb_files)

    idx = np.arange(n_files)

    tr_idx, va_idx = train_test_split(
        idx,
        test_size=0.15,
        random_state=123,
        shuffle=True
    )

    # tensors
    emb_tr = torch.tensor(
        emb_files[tr_idx],
        dtype=torch.float32
    )

    fp_tr = torch.tensor(
        first_pass[tr_idx],
        dtype=torch.float32
    )

    y_tr = torch.tensor(
        residuals[tr_idx],
        dtype=torch.float32
    )

    s_tr = torch.tensor(
        site_ids_all[tr_idx],
        dtype=torch.long
    )

    h_tr = torch.tensor(
        hours_all[tr_idx],
        dtype=torch.long
    )

    emb_va = torch.tensor(
        emb_files[va_idx],
        dtype=torch.float32
    )

    fp_va = torch.tensor(
        first_pass[va_idx],
        dtype=torch.float32
    )

    y_va = torch.tensor(
        residuals[va_idx],
        dtype=torch.float32
    )

    s_va = torch.tensor(
        site_ids_all[va_idx],
        dtype=torch.long
    )

    h_va = torch.tensor(
        hours_all[va_idx],
        dtype=torch.long
    )

    # ------------------------------------
    # Build model
    # ------------------------------------

    cfg = CFG["residual_ssm"]

    res_model = ResidualSSM(
        d_input=emb_full.shape[1],
        d_scores=N_CLASSES,
        d_model=cfg["d_model"],
        d_state=cfg["d_state"],
        n_classes=N_CLASSES,
        n_windows=N_WINDOWS,
        dropout=cfg["dropout"],
        n_sites=CFG["proto_ssm"]["n_sites"]
    ).to(DEVICE)

    opt = torch.optim.AdamW(
        res_model.parameters(),
        lr=cfg["lr"],
        weight_decay=1e-3
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg["lr"],
        epochs=cfg["n_epochs"],
        steps_per_epoch=1
    )

    best_loss = 1e9
    best_state = None
    wait = 0

    # ------------------------------------
    # Training loop
    # ------------------------------------

    for epoch in range(cfg["n_epochs"]):

        res_model.train()

        pred = res_model(
            emb_tr,
            fp_tr,
            site_ids=s_tr,
            hours=h_tr
        )

        loss = F.mse_loss(pred, y_tr)

        opt.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            res_model.parameters(),
            1.0
        )

        opt.step()
        scheduler.step()

        # val
        res_model.eval()

        with torch.no_grad():

            val_pred = res_model(
                emb_va,
                fp_va,
                site_ids=s_va,
                hours=h_va
            )

            val_loss = F.mse_loss(
                val_pred,
                y_va
            )

        if val_loss.item() < best_loss:

            best_loss = val_loss.item()

            best_state = {
                k: v.clone()
                for k, v in res_model.state_dict().items()
            }

            wait = 0

        else:
            wait += 1

        if wait >= cfg["patience"]:
            break

    if best_state is not None:
        res_model.load_state_dict(best_state)

    correction_weight = cfg["correction_weight"]

    LOGS["residual_ssm"] = {
        "params": res_model.count_parameters(),
        "best_val_mse": float(best_loss),
        "correction_weight": correction_weight
    }

    return res_model, correction_weight