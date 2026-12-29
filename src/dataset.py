# -*- coding: utf-8 -*-
"""Dataset container with explicit validation, cleaning and descriptive output."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CONTINUOUS, DATA_PATH, DEMOGRAPHICS, FEATURES, INSTITUTION_ORDER,
    REQUIRED_COLUMNS, TARGET,
)
from .exceptions import DataLoadError, DataQualityError, SchemaError


class StudentMentalHealthDataset:
    """Load, validate and clean the UK student mental-health dataset.

    Parameters
    ----------
    path : str or pathlib.Path
        Location of the de-identified CSV file.
    target : str
        Binary screening outcome, coded 1 for SBQ-R >= 7 and 0 otherwise.

    Notes
    -----
    The raw survey has 1,408 rows.  Seven rows are excluded because the outcome,
    age, PQ-16 score or sex code is unusable.  Fifteen rows with a missing
    institution are retained under the label ``Missing``.  All exclusions are
    already flagged by ``included_primary`` in the distributed analysis file.
    """

    def __init__(self, path=DATA_PATH, target: str = TARGET):
        self.path = path
        self.target = target
        self.raw: pd.DataFrame | None = None
        self.data: pd.DataFrame | None = None
        self.cleaning_log: dict = {}

    # ------------------------------------------------------------------
    # Loading and validation
    # ------------------------------------------------------------------
    def load(self) -> "StudentMentalHealthDataset":
        """Read the CSV, wrapping I/O and parsing errors in DataLoadError."""
        try:
            raw = pd.read_csv(self.path)
        except FileNotFoundError as exc:
            raise DataLoadError(f"data file not found: {self.path}") from exc
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise DataLoadError(f"cannot parse data file: {exc}") from exc
        except OSError as exc:
            raise DataLoadError(f"cannot read data file: {exc}") from exc

        self.raw = raw
        self._validate()
        return self

    def _validate(self) -> None:
        """Raise SchemaError or DataQualityError for structural problems."""
        if self.raw is None or self.raw.empty:
            raise SchemaError("empty data file")

        missing = [c for c in REQUIRED_COLUMNS if c not in self.raw.columns]
        if missing:
            raise SchemaError("missing required columns: " + ", ".join(missing))

        if self.raw["row_id"].duplicated().any():
            raise DataQualityError("duplicate row_id values")

        target = self.raw[self.target]
        observed = set(target.dropna().unique().tolist())
        if not observed.issubset({0, 1}):
            raise DataQualityError(f"target must be 0/1, got: {sorted(observed)}")

        ranges = {
            "age": (18, 80), "sbq": (3, 18), "phq8": (0, 24), "gad7": (0, 21),
            "pq16": (0, 16), "loneliness": (20, 80), "insomnia": (0, 32),
            "stress": (0, 40),
        }
        for col, (low, high) in ranges.items():
            s = pd.to_numeric(self.raw[col], errors="coerce")
            bad = s.notna() & ((s < low) | (s > high))
            if bad.any():
                raise DataQualityError(f"{col} has out-of-range values: {self.raw.loc[bad, col].head(5).tolist()}")

        if "included_primary" not in self.raw.columns:
            raise SchemaError("missing included_primary column")
        if not set(self.raw["included_primary"].dropna().unique()).issubset({0, 1}):
            raise DataQualityError("included_primary must be 0/1")

    def clean(self) -> "StudentMentalHealthDataset":
        """Apply documented exclusions and return self for method chaining."""
        if self.raw is None:
            raise DataQualityError("call load() before clean()")

        raw = self.raw.copy()
        keep = raw["included_primary"] == 1
        data = raw.loc[keep].copy()

        if data.empty:
            raise DataQualityError("no analysable rows after exclusions")

        needed = FEATURES + [self.target]
        if data[needed].isna().any().any():
            cols = data[needed].columns[data[needed].isna().any()].tolist()
            raise DataQualityError("missing values in primary sample: " + ", ".join(cols))

        data[self.target] = data[self.target].astype(int)
        data = data.reset_index(drop=True)
        self.data = data
        self.cleaning_log = {
            "n_raw": int(len(raw)),
            "n_analysis": int(len(data)),
            "n_excluded": int((~keep).sum()),
            "events": int(data[self.target].sum()),
            "prevalence": float(data[self.target].mean()),
            "n_institutions": int(data["institution_group"].nunique()),
        }
        return self

    # ------------------------------------------------------------------
    # Convenience properties and summaries
    # ------------------------------------------------------------------
    @property
    def frame(self) -> pd.DataFrame:
        if self.data is None:
            raise DataQualityError("call load().clean() before accessing the frame")
        return self.data

    def summary(self) -> dict:
        d = self.frame
        return {
            **self.cleaning_log,
            "age_mean": float(d["age"].mean()),
            "age_sd": float(d["age"].std(ddof=1)),
            "female_pct": float(d["female"].mean() * 100),
            "white_pct": float(d["white"].mean() * 100),
            "undergrad_pct": float(d["undergrad"].mean() * 100),
            "institution_counts": d["institution_group"].value_counts().reindex(
                INSTITUTION_ORDER, fill_value=0).to_dict(),
        }

    def missing_table(self) -> pd.DataFrame:
        """Raw missingness for the fields that matter for analysis."""
        raw = self.raw if self.raw is not None else self.load().raw
        cols = ["age", "sbq", "pq16", "institution_group", "loneliness", "insomnia",
                "stress", "phq8", "gad7", "white", "undergrad", "female"]
        rows = []
        for c in cols:
            rows.append({"field": c, "missing": int(raw[c].isna().sum()),
                         "missing_pct": float(raw[c].isna().mean() * 100)})
        return pd.DataFrame(rows)

    def exclusion_table(self) -> pd.DataFrame:
        """Counts of the seven excluded records from the raw file."""
        raw = self.raw if self.raw is not None else self.load().raw
        excluded = raw[raw["included_primary"] == 0]
        reasons = {
            "SBQ-R 缺失": int(excluded["sbq"].isna().sum()),
            "年龄缺失": int(excluded["age"].isna().sum()),
            "PQ-16 缺失": int(excluded["pq16"].isna().sum()),
            "Sex code 3": int((excluded.get("sex_code", pd.Series(index=excluded.index)) == 3).sum()),
        }
        return pd.DataFrame({"reason": list(reasons), "n": list(reasons.values())})

    def outcome_summary(self) -> pd.DataFrame:
        return pd.DataFrame({
            "group": ["SBQ-R <7", "SBQ-R >=7"],
            "n": [int((self.frame[self.target] == 0).sum()), int((self.frame[self.target] == 1).sum())],
        })

    def institution_table(self) -> pd.DataFrame:
        d = self.frame
        rows = []
        for g in INSTITUTION_ORDER:
            sub = d[d["institution_group"] == g]
            rows.append({"institution": g, "n": int(len(sub)),
                         "events": int(sub[self.target].sum()),
                         "prevalence": float(sub[self.target].mean()) if len(sub) else np.nan})
        return pd.DataFrame(rows)

    def sample_table(self) -> pd.DataFrame:
        """Descriptive table stratified by the screening outcome."""
        d = self.frame
        pos, neg = d[d[self.target] == 1], d[d[self.target] == 0]

        def mean_sd(s: pd.Series) -> str:
            return f"{s.mean():.1f} ({s.std(ddof=1):.1f})"

        def n_pct(mask: pd.Series) -> str:
            return f"{int(mask.sum())} ({mask.mean() * 100:.1f})"

        def smd_cont(col: str) -> float:
            s1, s0 = pos[col].std(ddof=1), neg[col].std(ddof=1)
            denom = np.sqrt((s1 ** 2 + s0 ** 2) / 2)
            return float((pos[col].mean() - neg[col].mean()) / denom) if denom else np.nan

        def smd_bin(mask: str) -> float:
            p1, p0 = pos[mask].mean(), neg[mask].mean()
            denom = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
            return float((p1 - p0) / denom) if denom else np.nan

        rows = [
            ("N", f"{len(d)}", f"{len(neg)}", f"{len(pos)}", ""),
            ("年龄（岁）", mean_sd(d["age"]), mean_sd(neg["age"]), mean_sd(pos["age"]), f"{smd_cont('age'):.2f}"),
            ("女性", n_pct(d["female"]), n_pct(neg["female"]), n_pct(pos["female"]), f"{smd_bin('female'):.2f}"),
            ("本科在读", n_pct(d["undergrad"]), n_pct(neg["undergrad"]), n_pct(pos["undergrad"]), f"{smd_bin('undergrad'):.2f}"),
            ("White 族裔", n_pct(d["white"]), n_pct(neg["white"]), n_pct(pos["white"]), f"{smd_bin('white'):.2f}"),
        ]
        for g in INSTITUTION_ORDER:
            rows.append((f"院校 {g}", n_pct(d["institution_group"] == g),
                         n_pct(neg["institution_group"] == g), n_pct(pos["institution_group"] == g), "—"))
        scales = [
            ("孤独（UCLA-3）", "loneliness"),
            ("失眠严重度（32−SCI）", "insomnia"),
            ("压力（PSS-10）", "stress"),
            ("抑郁（PHQ-8）", "phq8"),
            ("焦虑（GAD-7）", "gad7"),
            ("精神病样体验（PQ-16）", "pq16"),
            ("SBQ-R 总分", "sbq"),
        ]
        for lab, col in scales:
            rows.append((lab, mean_sd(d[col]), mean_sd(neg[col]), mean_sd(pos[col]), f"{smd_cont(col):.2f}"))
        p1 = float((pos["phq_item9"] > 0).mean())
        p0 = float((neg["phq_item9"] > 0).mean())
        denom = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
        smd_item9 = (p1 - p0) / denom if denom else np.nan
        rows.append(("PHQ-9 条目 9 >0", n_pct(d["phq_item9"] > 0), n_pct(neg["phq_item9"] > 0),
                     n_pct(pos["phq_item9"] > 0), f"{smd_item9:.2f}"))
        return pd.DataFrame(rows, columns=["特征", "总体 (n=1401)", "SBQ-R <7 (n=879)",
                                           "SBQ-R ≥7 (n=522)", "SMD"])

    def group_difference_table(self) -> pd.DataFrame:
        """SMD and group means for the ten predictors used by the models."""
        d = self.frame
        pos, neg = d[d[self.target] == 1], d[d[self.target] == 0]
        labels = {
            "age": "年龄", "female": "女性", "undergrad": "本科", "white": "White 族裔",
            "loneliness": "孤独（UCLA-3）", "insomnia": "失眠严重度", "stress": "压力（PSS-10）",
            "phq8": "PHQ-8", "gad7": "GAD-7", "pq16": "PQ-16",
        }
        rows = []
        for col in ["age", "female", "undergrad", "white", "loneliness", "insomnia",
                    "stress", "phq8", "gad7", "pq16"]:
            p1, p0 = pos[col].mean(), neg[col].mean()
            if col in {"female", "undergrad", "white"}:
                denom = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
            else:
                denom = np.sqrt((pos[col].var(ddof=1) + neg[col].var(ddof=1)) / 2)
            rows.append({"variable": labels[col], "overall": d[col].mean(),
                         "negative": p0, "positive": p1,
                         "smd": float((p1 - p0) / denom) if denom else np.nan})
        return pd.DataFrame(rows).sort_values("smd")


def load_clean_dataset(path=DATA_PATH) -> StudentMentalHealthDataset:
    """Function wrapper that loads and cleans the dataset."""
    return StudentMentalHealthDataset(path).load().clean()
