SEED = 2026
NUM_FOLDS = 5
CROP_SIZE = 384
MATCHED_STEPS = (10250, 20500, 30750, 41000)
CKPT_KINDS = ("ema", "raw")
BASELINE_KEY = "unstained"
PACKAGES = ("vhe-proposed", "vhe-cut", "vhe-cyclegan", "vhe-gcgan")

MODEL_FAMILIES = {
    "proposed_stage1": {
        "package": "vhe-proposed",
        "manifest_family": "proposed",
        "arch": "proposed",
        "fixed_rel": "step2_start/gen_005000.pt",
        "fixed_step": 5000,
        "prefix": "prop1",
    },
    "proposed_full": {
        "package": "vhe-proposed",
        "manifest_family": "proposed",
        "arch": "proposed",
        "fixed_rel": "step3_cons/gen_002000.pt",
        "fixed_step": 2000,
        "prefix": "propf",
    },
    "proposed_match": {
        "package": "vhe-proposed",
        "manifest_family": "proposed",
        "arch": "proposed",
        "fixed_rel": "step3_match/gen_002000.pt",
        "fixed_step": 2000,
        "prefix": "propm",
    },
    "cut_matched": {
        "package": "vhe-cut",
        "manifest_family": "cut",
        "arch": "cut",
        "fixed_rel": None,
        "fixed_step": None,
        "prefix": "cut",
    },
    "cyclegan_matched": {
        "package": "vhe-cyclegan",
        "manifest_family": "cyclegan_matched",
        "arch": "cyclegan",
        "fixed_rel": None,
        "fixed_step": None,
        "prefix": "cyc",
    },
    "gcgan_matched": {
        "package": "vhe-gcgan",
        "manifest_family": "gcgan_matched",
        "arch": "gcgan",
        "fixed_rel": None,
        "fixed_step": None,
        "prefix": "gcgan",
    },
}

SELECTABLE_FAMILIES = tuple(k for k, v in MODEL_FAMILIES.items() if v["fixed_rel"] is None)
FIXED_FAMILIES = tuple(k for k, v in MODEL_FAMILIES.items() if v["fixed_rel"] is not None)
FAMILY_ORDER = (
    BASELINE_KEY,
    "proposed_stage1",
    "proposed_full",
    "proposed_match",
    "cut_matched",
    "cyclegan_matched",
    "gcgan_matched",
)

PRIORITY_PAIRS = (
    ("proposed_match", "proposed_full"),
    ("proposed_match", "cut_matched"),
    ("proposed_match", "cyclegan_matched"),
    ("proposed_match", "gcgan_matched"),
    ("proposed_match", "proposed_stage1"),
    ("proposed_full", "cut_matched"),
    ("proposed_full", "cyclegan_matched"),
    ("proposed_full", "gcgan_matched"),
    ("proposed_full", "proposed_stage1"),
    ("proposed_stage1", "cut_matched"),
    ("proposed_stage1", "cyclegan_matched"),
    ("proposed_stage1", "gcgan_matched"),
    ("cut_matched", "cyclegan_matched"),
    ("cut_matched", "gcgan_matched"),
    ("cyclegan_matched", "gcgan_matched"),
)

STABILITY_KEYS = (
    "nuc_rot90",
    "coarse_rot90",
    "nuc_flip",
    "coarse_flip",
    "nuc_shift2",
    "coarse_shift2",
    "nuc_noise",
    "coarse_noise",
    "in_fine",
    "in_coarse",
)
STABILITY_DIFF_KEYS = ("nuc_rot90", "nuc_flip", "in_fine", "in_coarse")

SELECTION_RULE = "lowest_val_kid_among_8_tie_higher_step_then_ema"
FIXED_RULES = {
    "proposed_stage1": "fixed_step2_start_5000",
    "proposed_full": "fixed_step3_cons_2000",
    "proposed_match": "fixed_step3_match_2000",
}

PHIKON_REPO_ID = "owkin/phikon-v2"
PHIKON_FILENAME = "model.safetensors"
PHIKON_SHA256 = "261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569"
PHIKON_SIZE = 1213455560

RUIFROK_HE_DAB = (
    (0.65, 0.70, 0.29),
    (0.07, 0.99, 0.11),
    (0.27, 0.57, 0.78),
)

MACENKO_PROFILES = {
    "10X": {
        "v_h": (0.6545, 0.6515, 0.3837),
        "v_e": (0.2141, 0.9750, 0.0588),
        "i0_ref": (0.706, 0.718, 0.706),
    },
    "4X": {
        "v_h": (0.6872, 0.6128, 0.3902),
        "v_e": (0.1515, 0.9877, 0.0376),
        "i0_ref": (0.617, 0.629, 0.623),
    },
}

OUTSIDE_LEGACY_VALTEST_IDS = (
    1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    19, 21, 22, 24, 27, 28, 29, 30, 32, 33, 36, 38, 40, 41, 42, 43,
)

T_CRIT_975_BY_N = {
    2: 12.706204736174694,
    3: 4.302652729749462,
    4: 3.1824463052837078,
    5: 2.7764451051977934,
    6: 2.5705818356363146,
    7: 2.4469118511449786,
    8: 2.364624251592784,
    9: 2.306004135204166,
    10: 2.262157162798205,
    11: 2.228138851986274,
    12: 2.200985160091639,
    13: 2.1788128296672284,
    14: 2.1603686564627913,
    15: 2.144786687917804,
    16: 2.131449545559776,
    17: 2.1199052992212546,
    18: 2.1098155778333156,
    19: 2.1009220402410382,
    20: 2.0930240544083087,
    21: 2.085963447265864,
    22: 2.0796138447276795,
    23: 2.0738730679040254,
    24: 2.0686576104190486,
    25: 2.0638985616280245,
    26: 2.0595385527532972,
    27: 2.0555294386428735,
    28: 2.0518305164802846,
    29: 2.0484071417952454,
    30: 2.045229642132703,
    31: 2.0422724563012378,
    32: 2.039513446396408,
    33: 2.0369333434601016,
    34: 2.0345152974493383,
    35: 2.0322445093177186,
    36: 2.030107928250343,
    37: 2.0280940009804502,
    38: 2.0261924630291093,
    39: 2.0243941639119694,
    40: 2.022690920036761,
    41: 2.021075390306273,
    42: 2.019540970441376,
    43: 2.0180817028184443,
    44: 2.016692199227824,
    45: 2.0153675744437636,
    46: 2.014103388880846,
    47: 2.012895598919429,
    48: 2.0117405137297655,
    49: 2.010634757624232,
    50: 2.0095752371292392,
}

TRAINVAL_BANK_FILES = tuple(
    f"10X_full/{split}_{dom}{ext}"
    for split in ("train", "val")
    for dom in ("tho", "he")
    for ext in (".npy", "_records.json")
) + (
    "10X_full/train_meta.json",
    "10X_full/val_meta.json",
)
TRAINVAL_BANK_OPTIONAL = (
    "10X_full/train_he_is_native.npy",
    "10X_full/val_he_is_native.npy",
)
TEST_BANK_FILES = (
    "10X_test/test_tho.npy",
    "10X_test/test_he.npy",
    "10X_test/test_tho_records.json",
    "10X_test/test_he_records.json",
    "10X_test/test_meta.json",
    "10X_test/test_patient_ids.json",
    "10X_test/test_he_is_native.npy",
)

EVAL_LOCK_SCHEMA = "scored_once_eval_v1"
LEAK_CERT_SCHEMA = "leak_check_v1"
VAL_SCORES_SCHEMA = "val_scores_eval_v1"
SELECTION_SCHEMA = "selection_eval_v1"
TEST_SCORE_SCHEMA = "test_scores_eval_v1"
REAL_FOLD_SCHEMA = "real_fold_eval_v1"
TEST_DONE_SCHEMA = "test_done_eval_v1"
COMPARISON_SCHEMA = "comparison_eval_v1"
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".webps"})
WEIGHT_EXTENSIONS = frozenset({".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".npy"})


class EvalRefusedError(RuntimeError):
    pass
