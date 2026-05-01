# ==========================================
# FILE: inference/perch.py
# ==========================================

import re
import numpy as np
import pandas as pd
import tensorflow as tf
import torch

from config import CFG, MODEL_DIR, DEVICE
from data.loader import taxonomy, PRIMARY_LABELS, N_CLASSES
from data.loader import load_training_metadata
from data.loader import parse_soundscape_filename

dct = load_training_metadata()
Y_SC = dct['Y_SC']


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

BEST = CFG["best_fusion"]

birdclassifier = tf.saved_model.load(str(MODEL_DIR))
infer_fn = birdclassifier.signatures["serving_default"]


# --------------------------------------------------
# LOAD LABELS
# --------------------------------------------------

bc_labels = (
    pd.read_csv(MODEL_DIR / "assets" / "labels.csv")
    .reset_index()
    .rename(
        columns={
            "index": "bc_index",
            "inat2024_fsd50k": "scientific_name"
        }
    )
)

NO_LABEL_INDEX = len(bc_labels)


# --------------------------------------------------
# MANUAL FIXES
# --------------------------------------------------

MANUAL_SCIENTIFIC_NAME_MAP = {}


# --------------------------------------------------
# TAXONOMY MATCHING
# --------------------------------------------------

taxonomy = taxonomy.copy()

taxonomy["scientific_name_lookup"] = (
    taxonomy["scientific_name"]
    .replace(MANUAL_SCIENTIFIC_NAME_MAP)
)

bc_lookup = bc_labels.rename(
    columns={"scientific_name": "scientific_name_lookup"}
)

mapping = taxonomy.merge(
    bc_lookup[
        ["scientific_name_lookup", "bc_index"]
    ],
    on="scientific_name_lookup",
    how="left"
)

mapping["bc_index"] = (
    mapping["bc_index"]
    .fillna(NO_LABEL_INDEX)
    .astype(int)
)

label_to_bc_index = (
    mapping
    .set_index("primary_label")["bc_index"]
)

BC_INDICES = np.array(
    [
        int(label_to_bc_index.loc[c])
        for c in PRIMARY_LABELS
    ],
    dtype=np.int32
)


# --------------------------------------------------
# MASKS
# --------------------------------------------------

MAPPED_MASK = BC_INDICES != NO_LABEL_INDEX

MAPPED_POS = np.where(MAPPED_MASK)[0].astype(np.int32)
UNMAPPED_POS = np.where(~MAPPED_MASK)[0].astype(np.int32)

MAPPED_BC_INDICES = BC_INDICES[MAPPED_MASK]


# --------------------------------------------------
# TAXONOMY GROUPS
# --------------------------------------------------

CLASS_NAME_MAP = (
    taxonomy
    .set_index("primary_label")["class_name"]
    .to_dict()
)

TEXTURE_TAXA = {
    "Amphibia",
    "Insecta"
}


# --------------------------------------------------
# ACTIVE CLASSES
# --------------------------------------------------

label_to_idx = {
    c: i for i, c in enumerate(PRIMARY_LABELS)
}

ACTIVE_CLASSES = [
    PRIMARY_LABELS[i]
    for i in np.where(Y_SC.sum(axis=0) > 0)[0]
]


idx_active_texture = np.array(
    [
        label_to_idx[c]
        for c in ACTIVE_CLASSES
        if CLASS_NAME_MAP.get(c) in TEXTURE_TAXA
    ],
    dtype=np.int32
)

idx_active_event = np.array(
    [
        label_to_idx[c]
        for c in ACTIVE_CLASSES
        if CLASS_NAME_MAP.get(c) not in TEXTURE_TAXA
    ],
    dtype=np.int32
)

idx_mapped_active_texture = idx_active_texture[MAPPED_MASK[idx_active_texture]]
idx_mapped_active_event = idx_active_event[MAPPED_MASK[idx_active_event]]

idx_unmapped_active_texture = idx_active_texture[~MAPPED_MASK[idx_active_texture]]
idx_unmapped_active_event = idx_active_event[~MAPPED_MASK[idx_active_event]]

idx_unmapped_inactive = np.array(
    [i for i in UNMAPPED_POS if PRIMARY_LABELS[i] not in ACTIVE_CLASSES],
    dtype=np.int32
)

# Build automatic genus proxies for unmapped non-sonotypes
unmapped_df = mapping[mapping["bc_index"] == NO_LABEL_INDEX].copy()
unmapped_non_sonotype = unmapped_df[
    ~unmapped_df["primary_label"].astype(str).str.contains("son", na=False)
].copy()

# --------------------------------------------------
# GENUS PROXIES
# --------------------------------------------------

def get_genus_hits(scientific_name):

    genus = str(scientific_name).split()[0]

    hits = bc_labels[
        bc_labels["scientific_name"]
        .astype(str)
        .str.match(
            rf"^{re.escape(genus)}\s",
            na=False
        )
    ].copy()

    return genus, hits


unmapped_df = mapping[
    mapping["bc_index"] == NO_LABEL_INDEX
].copy()

unmapped_non_sonotype = unmapped_df[
    ~unmapped_df["primary_label"]
    .astype(str)
    .str.contains("son", na=False)
].copy()

proxy_map = {}

for _, row in unmapped_non_sonotype.iterrows():

    target = row["primary_label"]
    sci = row["scientific_name"]

    genus, hits = get_genus_hits(sci)

    if len(hits) > 0:

        proxy_map[target] = {
            "target_scientific_name": sci,
            "genus": genus,
            "bc_indices": hits["bc_index"].tolist(),
            "proxy_scientific_names":
                hits["scientific_name"].tolist()
        }


# --------------------------------------------------
# SELECT PROXY TARGETS
# --------------------------------------------------

PROXY_TAXA = {
    "Amphibia",
    "Insecta",
    "Aves"
}

SELECTED_PROXY_TARGETS = sorted(
    [
        t for t in proxy_map.keys()
        if CLASS_NAME_MAP.get(t) in PROXY_TAXA
    ]
)

selected_proxy_pos = np.array(
    [
        label_to_idx[c]
        for c in SELECTED_PROXY_TARGETS
    ],
    dtype=np.int32
)

selected_proxy_pos_to_bc = {
    label_to_idx[target]:
    np.array(
        proxy_map[target]["bc_indices"],
        dtype=np.int32
    )
    for target in SELECTED_PROXY_TARGETS
}


idx_selected_proxy_active_texture = np.intersect1d(selected_proxy_pos, idx_active_texture)
idx_selected_prioronly_active_texture = np.setdiff1d(idx_unmapped_active_texture, selected_proxy_pos)
idx_selected_prioronly_active_event = np.setdiff1d(idx_unmapped_active_event, selected_proxy_pos)


# --------------------------------------------------
# PRINT INFO
# --------------------------------------------------

print(f"Mapped classes: {MAPPED_MASK.sum()} / {N_CLASSES}")
print(f"Unmapped classes: {(~MAPPED_MASK).sum()}")
print("Proxy targets:", SELECTED_PROXY_TARGETS)



###########################################
# PERCH INFERENCE ENGINE
###########################################


# ==========================================
# AUDIO READER
# ==========================================

import gc
import soundfile as sf
import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm.auto import tqdm

from config import (
    SR,
    FILE_SAMPLES,
    WINDOW_SAMPLES,
    N_WINDOWS,
    CFG
)


def read_soundscape_60s(path):

    y, sr = sf.read(
        path,
        dtype="float32",
        always_2d=False
    )

    if y.ndim == 2:
        y = y.mean(axis=1)

    if sr != SR:
        raise ValueError(
            f"Unexpected sample rate {sr}"
        )

    if len(y) < FILE_SAMPLES:
        y = np.pad(
            y,
            (0, FILE_SAMPLES - len(y))
        )

    elif len(y) > FILE_SAMPLES:
        y = y[:FILE_SAMPLES]

    return y


# ==========================================
# MAIN PERCH INFERENCE
# ==========================================

def infer_perch_with_embeddings(
    paths,
    batch_files=16,
    verbose=True,
    proxy_reduce="max"
):

    paths = [Path(p) for p in paths]

    n_files = len(paths)

    n_rows = n_files * N_WINDOWS

    row_ids = np.empty(n_rows, dtype=object)
    filenames = np.empty(n_rows, dtype=object)
    sites = np.empty(n_rows, dtype=object)
    hours = np.empty(n_rows, dtype=np.int16)

    scores = np.zeros(
        (n_rows, N_CLASSES),
        dtype=np.float32
    )

    embeddings = np.zeros(
        (n_rows, 1536),
        dtype=np.float32
    )

    write_row = 0

    iterator = range(0, n_files, batch_files)

    if verbose:
        iterator = tqdm(
            iterator,
            total=(n_files + batch_files - 1) // batch_files,
            desc="Perch batches"
        )

    for start in iterator:

        batch_paths = paths[start:start + batch_files]

        batch_n = len(batch_paths)

        x = np.empty(
            (batch_n * N_WINDOWS, WINDOW_SAMPLES),
            dtype=np.float32
        )

        batch_row_start = write_row

        x_pos = 0

        for path in batch_paths:

            y = read_soundscape_60s(path)

            x[x_pos:x_pos + N_WINDOWS] = y.reshape(
                N_WINDOWS,
                WINDOW_SAMPLES
            )

            meta = parse_soundscape_filename(path.name)

            stem = path.stem

            row_ids[
                write_row:write_row + N_WINDOWS
            ] = [
                f"{stem}_{t}"
                for t in range(5, 65, 5)
            ]

            filenames[
                write_row:write_row + N_WINDOWS
            ] = path.name

            sites[
                write_row:write_row + N_WINDOWS
            ] = meta["site"]

            hours[
                write_row:write_row + N_WINDOWS
            ] = meta["hour_utc"]

            x_pos += N_WINDOWS
            write_row += N_WINDOWS

        outputs = infer_fn(
            inputs=tf.convert_to_tensor(x)
        )

        logits = outputs["label"].numpy()

        emb = outputs["embedding"].numpy()

        scores[
            batch_row_start:write_row,
            MAPPED_POS
        ] = logits[:, MAPPED_BC_INDICES]

        embeddings[
            batch_row_start:write_row
        ] = emb

        # Proxy Classes
        for pos, bc_idx_arr in selected_proxy_pos_to_bc.items():

            sub = logits[:, bc_idx_arr]

            if proxy_reduce == "max":
                proxy_score = sub.max(axis=1)
            else:
                proxy_score = sub.mean(axis=1)

            scores[
                batch_row_start:write_row,
                pos
            ] = proxy_score

        del x, outputs, logits, emb
        gc.collect()

    meta_df = pd.DataFrame({

        "row_id": row_ids,
        "filename": filenames,
        "site": sites,
        "hour_utc": hours,

    })

    return meta_df, scores, embeddings


def temporal_shift_tta(emb_files, logits_files, model, site_ids, hours, shifts=[0, 1, -1]):
    """TTA by circular-shifting the 12-window embedding sequence."""
    all_preds = []
    model.eval()

    for shift in shifts:
        if shift == 0:
            e = emb_files
            l = logits_files
        else:
            e = np.roll(emb_files, shift, axis=1)
            l = np.roll(logits_files, shift, axis=1)

        with torch.no_grad():
            out, _, _ = model(
                torch.tensor(e, dtype=torch.float32, device= DEVICE),
                torch.tensor(l, dtype=torch.float32, device= DEVICE),
                site_ids=torch.tensor(site_ids, dtype=torch.long, device= DEVICE),
                hours=torch.tensor(hours, dtype=torch.long, device= DEVICE),
            )
            pred = out.detach().cpu().numpy().copy()

        if shift != 0:
            pred = np.roll(pred, -shift, axis=1)

        all_preds.append(pred)

    return np.mean(all_preds, axis=0)