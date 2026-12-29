# -*- coding: utf-8 -*-
"""Figures for the report: EDA overview, associations, differences and model comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats as sps
from sklearn.metrics import roc_curve

from .config import FIGURES, INSTITUTION_LABELS, INSTITUTION_ORDER, MODEL_LABELS
from .metrics import wilson_ci

BLUE = "#2F5597"
BLUE_L = "#8EA9DB"
RED = "#C0504D"
TEAL = "#4E8A7A"
GREY = "#7F7F7F"
LGREY = "#D9D9D9"
INK = "#222222"
HAIR = "#D9D9D9"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": HAIR,
    "axes.linewidth": 0.7,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _clean_axes(ax) -> None:
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def plot_overview(ds) -> None:
    d = ds.frame
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    scores = np.arange(3, 19)
    counts = d["sbq"].value_counts().reindex(scores, fill_value=0)
    colors = [BLUE_L if s < 7 else RED for s in scores]
    ax.bar(scores, counts.values, width=0.82, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(6.5, color=INK, ls="--", lw=1.0)
    ax.text(6.65, counts.max() * 0.95, "阈值 ≥7", fontsize=8.5, color=INK)
    ax.set_xlabel("SBQ-R 总分（3–18，越高风险越高）")
    ax.set_ylabel("学生人数")
    ax.set_title("A  筛查阳性分布：37.3% 达到 ≥7", loc="left", fontsize=10.5, pad=8)
    ax.set_xticks(scores)
    ax.set_xlim(2.3, 18.7)
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=BLUE_L, label="SBQ-R <7（n=879）"),
                       Patch(facecolor=RED, label="SBQ-R ≥7（n=522）")],
              loc="upper right", frameon=False, fontsize=8.0)
    _clean_axes(ax)

    ax = axes[1]
    rows = []
    for g in INSTITUTION_ORDER:
        sub = d[d["institution_group"] == g]
        k, n = int(sub["sbq_pos"].sum()), len(sub)
        lo, hi = wilson_ci(k, n)
        rows.append((g, n, 100 * k / n if n else np.nan, 100 * lo, 100 * hi))
    y = np.arange(len(rows))
    vals = [r[2] for r in rows]
    lo = [r[2] - r[3] for r in rows]
    hi = [r[4] - r[2] for r in rows]
    ax.barh(y, vals, xerr=[lo, hi], color=BLUE, alpha=0.9, height=0.62,
            error_kw={"ecolor": INK, "lw": 0.9, "capsize": 2.5})
    ax.axvline(37.26, color=RED, ls="--", lw=1.0)
    ax.text(38.4, -0.72, "总体 37.3%", color=RED, fontsize=8)
    for i, r in enumerate(rows):
        ax.text(min(r[4] + 1.0, 62), i, f"n={r[1]}", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([INSTITUTION_LABELS[r[0]] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.45, -0.95)
    ax.set_xlim(0, 68)
    ax.set_xlabel("SBQ-R ≥7 的比例（%，95% Wilson CI）")
    ax.set_title("B  各院校筛查阳性比例", loc="left", fontsize=10.5, pad=8)
    ax.grid(axis="x", alpha=0.45)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    _save(fig, "fig1_overview")


def plot_associations(ds) -> None:
    d = ds.frame
    pairs = [("sbq", "SBQ-R"), ("phq8", "PHQ-8"), ("phq_item9", "PHQ-9 条目9"),
             ("gad7", "GAD-7"), ("pss", "PSS-10"), ("ucla", "UCLA-3 孤独"),
             ("insomnia", "失眠严重度"), ("pq16", "PQ-16")]
    corr = d[[c for c, _ in pairs]].corr(method="pearson")
    labels = [l for _, l in pairs]
    corr.index = labels
    corr.columns = labels

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.22, 1]})
    ax = axes[0]
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.6)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(v) > 0.62 else "#222222")
    ax.set_title("A  Pearson 相关矩阵", loc="left", fontsize=10.5, pad=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1]
    item9 = d["phq_item9"].astype(int)
    groups = ["SBQ-R <7", "SBQ-R ≥7"]
    x = np.arange(2)
    bottom = np.zeros(2)
    cols = [LGREY, "#F2C14E", "#E08A5B", RED]
    for s in range(4):
        props = []
        for g in (0, 1):
            sub = item9[d["sbq_pos"] == g]
            props.append((sub == s).mean() * 100)
        ax.bar(x, props, bottom=bottom, color=cols[s], width=0.62,
               label=f"条目9 = {s}", edgecolor="white", linewidth=0.5)
        bottom += np.array(props)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("组内比例（%）")
    ax.set_title("B  PHQ-9 条目 9 的分布（泄漏线索）", loc="left", fontsize=10.5, pad=8)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.2)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    _save(fig, "fig2_associations")


def plot_differences(ds) -> None:
    d = ds.frame
    hi, lo = d[d["sbq_pos"] == 1], d[d["sbq_pos"] == 0]
    items = [("年龄", "age", "c"), ("女性", "female", "b"), ("本科", "undergrad", "b"),
             ("White 族裔", "white", "b"), ("孤独（UCLA-3）", "loneliness", "c"),
             ("失眠严重度", "insomnia", "c"), ("压力（PSS-10）", "stress", "c"),
             ("PHQ-8", "phq8", "c"), ("GAD-7", "gad7", "c"), ("PQ-16", "pq16", "c")]
    smds = []
    for lab, col, kind in items:
        p1, p0 = hi[col].mean(), lo[col].mean()
        if kind == "b":
            denom = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
        else:
            denom = np.sqrt((hi[col].var(ddof=1) + lo[col].var(ddof=1)) / 2)
        smds.append((lab, float((p1 - p0) / denom) if denom else np.nan))
    smds.sort(key=lambda z: z[1])

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax = axes[0]
    y = np.arange(len(smds))[::-1]
    vals = [v for _, v in smds]
    ax.barh(y, vals, color=[RED if v > 0 else BLUE for v in vals], height=0.62)
    ax.axvline(0, color=INK, lw=0.8)
    for yy, (lab, v) in zip(y, smds):
        ax.text(v + (0.04 if v >= 0 else -0.04), yy, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.2)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _ in smds], fontsize=7.8)
    ax.set_xlim(-0.25, 1.35)
    ax.set_xlabel("标准化均值差（SBQ-R ≥7 减 <7）")
    ax.set_title("A  预测变量的组间差异（SMD）", loc="left", fontsize=10.5, pad=8)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)
    _clean_axes(ax)

    ax = axes[1]
    sel = [("loneliness", "孤独"), ("insomnia", "失眠严重度"), ("stress", "压力"), ("phq8", "PHQ-8")]
    xs = np.linspace(-3.5, 3.5, 200)
    for i, (col, lab) in enumerate(sel):
        for grp, color, ls in [(lo, BLUE, "-"), (hi, RED, "--")]:
            z = (grp[col] - grp[col].mean()) / grp[col].std()
            kde = sps.gaussian_kde(z)
            ax.plot(xs, kde(xs) + i * 0.55, color=color, ls=ls, lw=1.4)
        ax.text(3.55, i * 0.55 + 0.05, lab, fontsize=7.6, va="center")
    ax.set_yticks([])
    ax.set_xlim(-3.5, 4.6)
    ax.set_ylim(-0.1, 2.25)
    ax.set_xlabel("组内标准化值（z）")
    ax.set_title("B  关键预测变量的分布：阴性 vs 阳性", loc="left", fontsize=10.5, pad=8)
    ax.legend(handles=[Patch(facecolor=BLUE, label="SBQ-R <7"), Patch(facecolor=RED, label="SBQ-R ≥7")],
              loc="upper left", frameon=False, fontsize=7.2)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "fig3_differences")


def _calibration_points(y: np.ndarray, p: np.ndarray, groups: int = 5):
    ranks = pd.Series(p).rank(method="first")
    g = pd.qcut(ranks, q=groups, labels=False)
    rows = []
    for k in range(groups):
        idx = (g == k).to_numpy()
        obs = y[idx].mean()
        se = np.sqrt(obs * (1 - obs) / idx.sum())
        rows.append((p[idx].mean(), obs, 1.96 * se))
    return rows


def plot_model_comparison(perf: pd.DataFrame, predictions: dict, y_test: np.ndarray) -> None:
    perf = perf.set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.85), gridspec_kw={"width_ratios": [1.05, 1, 0.95]})

    ax = axes[0]
    styles = {"logistic": (BLUE, "-", "Logistic 回归"), "random_forest": (RED, "--", "随机森林"),
              "gradient_boosting": (TEAL, "-.", "梯度提升树")}
    for name in ["logistic", "random_forest", "gradient_boosting"]:
        if name not in predictions:
            continue
        color, ls, lab = styles[name]
        fpr, tpr, _ = roc_curve(y_test, predictions[name])
        ax.plot(fpr, tpr, color=color, ls=ls, lw=1.8,
                label=f"{lab}  AUC={perf.loc[name, 'auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=LGREY, ls="--", lw=1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("1 − 特异度")
    ax.set_ylabel("灵敏度")
    ax.set_title("A  测试集 ROC 曲线", loc="left", fontsize=10.5, pad=8)
    ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    ax.grid(alpha=0.35)
    ax.set_axisbelow(True)
    _clean_axes(ax)

    ax = axes[1]
    for name in ["logistic", "random_forest", "gradient_boosting"]:
        if name not in predictions:
            continue
        color, ls, lab = styles[name]
        pts = _calibration_points(y_test, predictions[name], groups=5)
        ax.errorbar([r[0] for r in pts], [r[1] for r in pts], yerr=[r[2] for r in pts],
                    fmt="o", ms=4, color=color, ecolor=color, elinewidth=0.9,
                    capsize=2, label=lab)
    ax.plot([0, 1], [0, 1], color=LGREY, ls="--", lw=1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("预测风险（五分位均值）")
    ax.set_ylabel("观察事件比例")
    ax.set_title("B  校准曲线", loc="left", fontsize=10.5, pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7.2)
    ax.grid(alpha=0.35)
    ax.set_axisbelow(True)
    _clean_axes(ax)

    ax = axes[2]
    names = ["logistic", "random_forest", "gradient_boosting"]
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.17, [perf.loc[n, "cv_auc"] for n in names], height=0.32,
            color=BLUE_L, label="训练 5 折 CV")
    ax.barh(y - 0.17, [perf.loc[n, "auc"] for n in names], height=0.32,
            color=BLUE, label="测试集")
    for i, n in enumerate(names):
        ax.text(perf.loc[n, "cv_auc"] + 0.004, y[i] + 0.17, f"{perf.loc[n, 'cv_auc']:.3f}",
                va="center", fontsize=7.2)
        ax.text(perf.loc[n, "auc"] + 0.004, y[i] - 0.17, f"{perf.loc[n, 'auc']:.3f}",
                va="center", fontsize=7.2)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABELS[n] for n in names], fontsize=8.0)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("AUC")
    ax.set_title("C  CV（浅）与测试集（深）AUC", loc="left", fontsize=10.5, pad=8)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    _save(fig, "fig4_model_comparison")
