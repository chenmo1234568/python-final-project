# -*- coding: utf-8 -*-
"""Unit tests for the data container, custom exceptions and model interface.

Run from the project root:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH

FIXTURES = ROOT / "tests" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)
from src.dataset import StudentMentalHealthDataset, load_clean_dataset
from src.exceptions import (
    DataLoadError, DataQualityError, ModelConfigurationError, SchemaError,
)
from src.modeling import RiskModelBenchmark, split_dataset


class TestDataPipeline(unittest.TestCase):
    def test_load_and_clean_counts(self):
        ds = load_clean_dataset()
        self.assertEqual(len(ds.raw), 1408)
        self.assertEqual(len(ds.frame), 1401)
        self.assertEqual(int(ds.frame["sbq_pos"].sum()), 522)
        self.assertEqual(ds.cleaning_log["n_excluded"], 7)

    def test_missing_file_raises_load_error(self):
        with self.assertRaises(DataLoadError):
            StudentMentalHealthDataset(FIXTURES / "not_found.csv").load()

    def test_missing_column_raises_schema_error(self):
        df = pd.read_csv(DATA_PATH).drop(columns=["phq8"])
        path = FIXTURES / "missing_column.csv"
        df.to_csv(path, index=False)
        with self.assertRaises(SchemaError):
            StudentMentalHealthDataset(path).load()

    def test_invalid_target_raises_quality_error(self):
        df = pd.read_csv(DATA_PATH)
        df.loc[0, "sbq_pos"] = 2
        path = FIXTURES / "invalid_target.csv"
        df.to_csv(path, index=False)
        with self.assertRaises(DataQualityError):
            StudentMentalHealthDataset(path).load()

    def test_duplicate_id_raises_quality_error(self):
        df = pd.read_csv(DATA_PATH)
        df.loc[1, "row_id"] = df.loc[0, "row_id"]
        path = FIXTURES / "duplicate_id.csv"
        df.to_csv(path, index=False)
        with self.assertRaises(DataQualityError):
            StudentMentalHealthDataset(path).load()

    def test_split_is_stratified_and_disjoint(self):
        ds = load_clean_dataset()
        train, test = split_dataset(ds.frame)
        self.assertEqual((len(train), len(test)), (980, 421))
        self.assertEqual(int(train["sbq_pos"].sum()), 365)
        self.assertEqual(int(test["sbq_pos"].sum()), 157)
        self.assertTrue(set(train["row_id"]).isdisjoint(set(test["row_id"])))

    def test_unknown_model_raises_configuration_error(self):
        ds = load_clean_dataset()
        train, test = split_dataset(ds.frame)
        bench = RiskModelBenchmark(train, test)
        with self.assertRaises(ModelConfigurationError):
            bench.tune("xgboost")

    def test_summary_and_tables_have_expected_shape(self):
        ds = load_clean_dataset()
        s = ds.summary()
        self.assertEqual(s["events"], 522)
        self.assertAlmostEqual(s["prevalence"] * 100, 37.3, places=1)
        self.assertEqual(len(ds.sample_table()), 20)
        self.assertEqual(len(ds.group_difference_table()), 10)
        self.assertEqual(len(ds.missing_table()), 12)


if __name__ == "__main__":
    unittest.main()
