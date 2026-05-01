from pathlib import Path
import numpy as np
import torch

# =====================================================
# ROOT PATHS
# =====================================================
ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(r'E:\birdclef dataset')
MODEL_DIR = ROOT / "perch_model"
CACHE_DIR = ROOT / "cache"
WORK_DIR = ROOT / "working"
OUTPUT_DIR = ROOT / "outputs"

for p in [DATA_DIR, MODEL_DIR, CACHE_DIR, WORK_DIR, OUTPUT_DIR]:
    p.mkdir(exist_ok=True)

# =====================================================
# MODE
# =====================================================
MODE = "train"      # train / infer / debug

# =====================================================
# FILE PATHS
# =====================================================
BASE = DATA_DIR

TAXONOMY_PATH = BASE / "taxonomy.csv"
TRAIN_CSV_PATH = BASE / "train.csv"
SAMPLE_SUB_PATH = BASE / "sample_submission.csv"

TRAIN_AUDIO_DIR = BASE / "train_audio"
TEST_AUDIO_DIR = BASE / "test_soundscapes"

PERCH_CACHE_DIR = CACHE_DIR

# =====================================================
# AUDIO
# =====================================================
SR = 32000
WINDOW_SEC = 5
WINDOW_SAMPLES = SR * WINDOW_SEC
FILE_SAMPLES = 60 * SR
N_WINDOWS = 12

# =====================================================
# DEVICE
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# LOGS
# =====================================================
LOGS = {}

# =====================================================
# MAIN CONFIG
# =====================================================
CFG = {

    "mode": MODE,
    "verbose": MODE == "train",
    "oof_n_splits": 5,

    "run_oof_baseline": True,
    "run_probe_check": False,
    "run_probe_grid": False,

    "batch_files": 8,

    "proxy_reduce_grid": ["max", "mean"],
    "proxy_reduce": "max",

    "dryrun_n_files": 50,

    "full_cache_input_dir": PERCH_CACHE_DIR,
    "full_cache_work_dir": WORK_DIR / "perch_cache",
    'run_probe_grid' : True,
    "frozen_best_probe": {
    "pca_dim": 64,
    "min_pos": 8,
    "C": 0.25,
    "alpha": 0.4
},

    "best_fusion": {
        "lambda_event": 0.4,
        "lambda_texture": 1.0,
        "lambda_proxy_texture": 0.8,
        "smooth_texture": 0.35,
        "smooth_event": 0.15,
    },

    # ProtoSSM
    "proto_ssm": {"d_model": 128, "d_state": 16, "n_ssm_layers": 2,
                  "dropout": 0.15, "n_prototypes": 1, "n_sites": 20,
                  "meta_dim": 16, "use_cross_attn": True, "cross_attn_heads": 4},

    # Training
    "proto_ssm_train":{"n_epochs": 60, "lr": 1e-3,
                       "weight_decay": 2e-3, "val_ratio": 0.15,
                       "patience": 15, "pos_weight_cap": 30.0,
                       "distill_weight": 0.1, "proto_margin": 0.1,
                       "label_smoothing": 0.02, "oof_n_splits": 3,
                       "mixup_alpha": 0.3, "focal_gamma": 2.0, "swa_start_frac": 0.7,
                       "swa_lr": 5e-4},

    # Probe
    "probe_backend": "mlp",

    "mlp_params": {
        "hidden_layer_sizes": (128,),
        "activation": "relu",
        "max_iter": 300,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 15,
        "random_state": 42,
        "learning_rate_init": 0.001,
        "alpha": 0.01,
    },
    "lgbm_params": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "objective": "binary",
        "verbosity": -1,
        "random_state": 42,
    },

    # Thresholds
    "threshold_grid": np.array(
        [0.20, 0.30, 0.40, 0.50, 0.60],
        dtype=np.float32
    ),

    "tta_shifts": [0, 1, -1]
}

CFG["full_cache_work_dir"].mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("Data Dir:", DATA_DIR)
print("Cache Dir:", CACHE_DIR)