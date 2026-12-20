"""Experiment configuration for the rev9 robustness experiments (reviewer response)."""

# The 18 OpenML-CC18 datasets of the original study (data_id), with domain family.
DATASETS = {
    "kc1": (1067, "software-defect"), "kc2": (1063, "software-defect"), "pc1": (1068, "software-defect"),
    "pc3": (1050, "software-defect"), "pc4": (1049, "software-defect"),
    "diabetes": (37, "clinical"), "wdbc": (1510, "clinical"), "ilpd": (1480, "clinical"),
    "blood-transfusion": (1464, "clinical"),
    "credit-g": (31, "finance"), "churn": (40701, "finance"),
    "phoneme": (1489, "signal"), "wilt": (40983, "remote-sensing"), "ozone-level-8hr": (1487, "environmental"),
    "climate-model-crashes": (40994, "simulation"), "banknote-authentication": (1462, "image-features"),
    "qsar-biodeg": (1494, "chemistry"), "spambase": (44, "text-features"),
}

# Naturally incomplete binary datasets (OpenML name, version). Numeric columns only are used.
# The loader prints the realised missing fraction and skips a dataset if it has <1% missing
# numeric cells or cannot be fetched, so this list can be edited freely.
NATURAL_DATASETS = [
    ("sick", 1),            # thyroid lab values (TSH, T3, TT4, T4U, FTI) missing in routine care
    ("hepatitis", 1),       # clinical labs (ALK phosphate, SGOT, albumin, protime) missing
    ("colic", 1),           # horse colic: physiological measurements missing
    ("credit-approval", 1), # numeric application attributes partly missing
    ("cylinder-bands", 1),  # process-control measurements missing
    ("mammography", 1),     # replace/remove if it turns out to be complete in your OpenML mirror
]

MECHANISMS = ["MCAR", "MAR", "MNAR", "MNAR2"]
NEW_MECHANISMS = ["BLOCK", "MNARY"]          # grouped-feature outage; label-dependent MNAR
OUTAGE = "OUTAGE"                            # whole columns unavailable at deployment (test-only)
RATES = [0.1, 0.3, 0.5]
SCENARIOS = ["to", "tt"]
MASK_SEEDS = [0, 1, 2]
SPLIT_SEEDS = [42, 0, 1, 2, 3]               # 42 = the original split; 4 additional stratified splits
TEST_SIZE = 0.30

# Experiment registry: which arms run where. Every experiment re-runs its own built-in and mean
# arms so that all contrasts are paired within the new run.
EXPERIMENTS = {
    # E1: indicator decomposition + split robustness (Major concerns 1, 3, 6, 7)
    "E1": dict(model="tabpfn3", arms=["builtin", "ko", "mean"], mechanisms=MECHANISMS,
               scenarios=SCENARIOS, splits=SPLIT_SEEDS, seeds=MASK_SEEDS),
    # E2: baseline robustness on the original split (Major concern 4)
    "E2": dict(model="tabpfn3", arms=["builtin", "mean", "mice_default", "mice_clipped", "knn",
                                      "missforest", "missforest_big", "missforest_rf"],
               mechanisms=MECHANISMS, scenarios=SCENARIOS, splits=[42], seeds=[0]),
    # E3: second foundation model, within-model (Major concern 2) + TabICL negative control
    "E3a": dict(model="tabpfn25", arms=["builtin", "ko", "mean"], mechanisms=MECHANISMS,
                scenarios=SCENARIOS, splits=[42], seeds=MASK_SEEDS),
    "E3b": dict(model="tabicl", arms=["builtin", "mean", "missforest"], mechanisms=MECHANISMS,
                scenarios=SCENARIOS, splits=[42], seeds=[0]),
    # E4: realistic missingness patterns (Major concern 5)
    "E4": dict(model="tabpfn3", arms=["builtin", "ko", "mean", "missforest"],
               mechanisms=NEW_MECHANISMS + [OUTAGE], scenarios=SCENARIOS, splits=[42], seeds=MASK_SEEDS),
    # E6: XGBoost trained on complete vs mask-augmented data (Section 5.3 of the review)
    "E6": dict(model="xgb", arms=["xgb_native", "xgb_native_aug", "xgb_mean"], mechanisms=MECHANISMS,
               scenarios=["to"], splits=[42], seeds=MASK_SEEDS),
}
# E5 (naturally incomplete data) has its own runner: run_natural.py
