# -*- coding: utf-8 -*-
"""End-to-end analysis entry point.

Run from the project root:
    python run_analysis.py

The script loads and validates the CSV, performs the pre-specified split,
tunes three classifiers on the training set, evaluates them once on the test
set, writes tables/metrics and draws the four figures used in the report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import METRICS, MODEL_LABELS, MODEL_NAMES, SEED, TABLES, TARGET
from src.dataset import StudentMentalHealthDataset
from src.exceptions import ProjectError
from src.modeling import RiskModelBenchmark, split_dataset
from src.plotting import (
    plot_associations, plot_differences, plot_model_comparison, plot_overview,
)


def main() -> int:
    try:
        ds = StudentMentalHealthDataset().load().clean()
    except ProjectError as exc:
        print(f"[数据错误] {exc}")
        return 1

    summary = ds.summary()
    train, test = split_dataset(ds.frame)
    if len(train) != 980 or len(test) != 421:
        raise RuntimeError(f"划分样本量与预期不符：train={len(train)}, test={len(test)}")

    bench = RiskModelBenchmark(train, test)
    perf, tuning, comparisons = bench.run()
    effects = bench.logistic_effects()

    # ------------------------------------------------------------------
    # Save tables
    # ------------------------------------------------------------------
    ds.sample_table().to_csv(TABLES / "table1_sample.csv", index=False, encoding="utf-8-sig")
    ds.institution_table().to_csv(TABLES / "institution_summary.csv", index=False, encoding="utf-8-sig")
    ds.missing_table().to_csv(TABLES / "missingness.csv", index=False, encoding="utf-8-sig")
    ds.exclusion_table().to_csv(TABLES / "exclusions.csv", index=False, encoding="utf-8-sig")
    ds.group_difference_table().to_csv(TABLES / "eda_smd.csv", index=False, encoding="utf-8-sig")
    effects.to_csv(TABLES / "logistic_effects.csv", index=False, encoding="utf-8-sig")

    best_rows = []
    for name in MODEL_NAMES:
        search = bench.searches[name]
        best_rows.append({
            "model": name,
            "label": MODEL_LABELS[name],
            "search_space": bench.specs[name]["search_space"],
            "best_params": json.dumps(search.best_params_, ensure_ascii=False),
            "cv_auc": float(search.best_score_),
        })
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(TABLES / "table2_tuning.csv", index=False, encoding="utf-8-sig")
    tuning.to_csv(TABLES / "tuning_top_configs.csv", index=False, encoding="utf-8-sig")

    perf_out = perf.copy()
    perf_out.to_csv(TABLES / "table3_performance.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(METRICS / "model_comparisons.csv", index=False, encoding="utf-8-sig")

    pred = pd.DataFrame({
        "row_id": test["row_id"].to_numpy(),
        "y_true": bench.y_test,
        **{f"p_{name}": bench.predictions[name] for name in MODEL_NAMES if name in bench.predictions},
    })
    pred.to_csv(METRICS / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    plot_overview(ds)
    plot_associations(ds)
    plot_differences(ds)
    plot_model_comparison(perf, bench.predictions, bench.y_test)

    # ------------------------------------------------------------------
    # JSON summary
    # ------------------------------------------------------------------
    metrics = {
        "seed": SEED,
        "summary": summary,
        "split": {
            "n_train": int(len(train)), "events_train": int(train[TARGET].sum()),
            "n_test": int(len(test)), "events_test": int(test[TARGET].sum()),
        },
        "models": perf.set_index("model").to_dict(orient="index"),
        "comparisons": comparisons.to_dict(orient="records"),
    }
    with open(METRICS / "summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

    print("清洗后样本：", len(ds.frame), "事件：", summary["events"],
          f"({summary['prevalence'] * 100:.1f}%)")
    print("训练/测试：", len(train), len(test), "测试事件：", int(test[TARGET].sum()))
    print("\n模型性能：")
    cols = ["model_label", "cv_auc", "auc", "auc_ci_low", "auc_ci_high", "brier",
            "calibration_intercept", "calibration_slope", "sensitivity", "specificity", "ppv", "npv"]
    print(perf[cols].round(3).to_string(index=False))
    print("\n调参最优配置：")
    print(best_df[["label", "best_params", "cv_auc"]].round(3).to_string(index=False))
    print("\n输出目录：", ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
