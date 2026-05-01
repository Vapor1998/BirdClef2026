# ==========================================
# FILE: cache/perch_cache.py
# ==========================================

import json
import numpy as np
import pandas as pd

from pathlib import Path

from config import CFG, BASE
from inference.perch import infer_perch_with_embeddings
from metrics.scoring import macro_auc_skip_empty


# --------------------------------------------------
# FIND CACHE FILES
# --------------------------------------------------

def resolve_full_cache_paths():

    candidates = []

    candidates.append((
        CFG["full_cache_work_dir"] / "full_perch_meta.parquet",
        CFG["full_cache_work_dir"] / "full_perch_arrays.npz"
    ))

    if CFG["full_cache_input_dir"].exists():

        candidates.append((
            CFG["full_cache_input_dir"] / "full_perch_meta.parquet",
            CFG["full_cache_input_dir"] / "full_perch_arrays.npz"
        ))

    for meta_path, npz_path in candidates:

        if meta_path.exists() and npz_path.exists():
            return meta_path, npz_path

    return None, None


# --------------------------------------------------
# LOAD OR BUILD CACHE
# --------------------------------------------------

def load_or_build_perch_cache(
    full_files,
    full_truth,
    Y_SC,
    batch_files=8,
    verbose=True
):

    cache_meta, cache_npz = resolve_full_cache_paths()

    # -----------------------------
    # LOAD CACHE
    # -----------------------------
    if cache_meta is not None:

        print("Loading Perch cache...")

        meta_full = pd.read_parquet(cache_meta)

        arr = np.load(cache_npz)

        scores_full_raw = arr["scores_full_raw"].astype(np.float32)

        emb_full = arr["emb_full"].astype(np.float32)

    # -----------------------------
    # BUILD CACHE
    # -----------------------------
    else:

        print("No cache found. Running Perch...")

        full_paths = [
            BASE / "train_soundscapes" / fn
            for fn in full_files
        ]

        meta_full, scores_full_raw, emb_full = (
            infer_perch_with_embeddings(
                full_paths,
                batch_files=batch_files,
                verbose=verbose,
                proxy_reduce=CFG["proxy_reduce"]
            )
        )

        out_meta = (
            CFG["full_cache_work_dir"] /
            "full_perch_meta.parquet"
        )

        out_npz = (
            CFG["full_cache_work_dir"] /
            "full_perch_arrays.npz"
        )

        out_meta.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        meta_full.to_parquet(
            out_meta,
            index=False
        )

        np.savez_compressed(
            out_npz,
            scores_full_raw=scores_full_raw,
            emb_full=emb_full
        )

        print("Cache saved.")

    # -----------------------------
    # ALIGN LABELS
    # -----------------------------
    full_truth_aligned = (
        full_truth
        .set_index("row_id")
        .loc[meta_full["row_id"]]
        .reset_index()
    )

    Y_FULL = Y_SC[
        full_truth_aligned["index"].to_numpy()
    ]

    return (
        meta_full,
        scores_full_raw,
        emb_full,
        Y_FULL
    )