# -*- coding: utf-8 -*-
"""Project paths, constants and modelling specification."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "analysis_data.csv"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
METRICS = OUTPUTS / "metrics"

for _p in (OUTPUTS, FIGURES, TABLES, METRICS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 20261215
TEST_SIZE = 0.30
TARGET = "sbq_pos"

# Ten pre-specified predictors.  age5 is age in five-year units; insomnia is
# 32 - SCI so that higher values indicate worse sleep.
FEATURES = [
    "age5", "female", "undergrad", "white",
    "loneliness", "insomnia", "stress", "phq8", "gad7", "pq16",
]
CONTINUOUS = ["loneliness", "insomnia", "stress", "phq8", "gad7", "pq16"]
DEMOGRAPHICS = ["age5", "female", "undergrad", "white"]

REQUIRED_COLUMNS = [
    "row_id", "age", "age5", "female", "undergrad", "white",
    "institution_group", "loneliness", "insomnia", "stress",
    "phq8", "gad7", "pq16", "sbq", "sbq_pos", "included_primary", "phq_item9",
]

INSTITUTION_ORDER = ["A", "B", "C", "D", "E", "Other", "Missing"]
INSTITUTION_LABELS = {
    "A": "院校 A", "B": "院校 B", "C": "院校 C", "D": "院校 D",
    "E": "院校 E", "Other": "其他院校", "Missing": "院校缺失",
}

MODEL_NAMES = ["logistic", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "logistic": "Logistic 回归",
    "random_forest": "随机森林",
    "gradient_boosting": "梯度提升树",
}

# Data provenance
SOURCE_URL = "https://doi.org/10.6084/m9.figshare.24052236.v2"
ARTICLE_URL = "https://doi.org/10.1038/s41597-023-02520-5"
