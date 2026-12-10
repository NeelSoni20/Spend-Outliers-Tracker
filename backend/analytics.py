"""Pandas & NumPy expense analytics, outlier detection, and budget burn-rate engine."""

from __future__ import annotations

import calendar
import datetime as dt
import os
import re
from typing import Literal

import numpy as np
import pandas as pd

from generate_data import DATA_PATH, generate_expenses_csv

SensitivityMode = Literal["standard", "strict"]

CATEGORY_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "Food",
        re.compile(
            r"zomato|swiggy|canteen|tea|chai|coffee|udupi|biryani|cafe|restaurant|bakery|pizza|burger",
            re.IGNORECASE,
        ),
    ),
    (
        "Travel",
        re.compile(
            r"rapido|irctc|auto|bus|uber|ola|metro|petrol|fuel|train|cab|rickshaw|flight|indigo",
            re.IGNORECASE,
        ),
    ),
    (
        "Essentials",
        re.compile(
            r"blinkit|zepto|bigbasket|dmart|pharmacy|medplus|apollo|grocery|milk|wifi|jio|airtel|electricity|rent",
            re.IGNORECASE,
        ),
    ),
    (
        "Leisure",
        re.compile(
            r"bookmyshow|pvr|inox|netflix|spotify|cinema|movie|steam|gaming|concert|book|crossword",
            re.IGNORECASE,
        ),
    ),
]


def load_expenses(csv_path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return generate_expenses_csv(csv_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame(columns=["id", "date", "amount", "merchant", "category"])
    df["id"] = df["id"].astype(str)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["date"] = df["date"].astype(str)
    df["merchant"] = df["merchant"].astype(str)
    df["category"] = df["category"].fillna("Other").astype(str)
    return df


def save_expenses(df: pd.DataFrame, csv_path: str = DATA_PATH) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)


def auto_categorize(merchant: str, category: str | None = None) -> str:
    if category and category.strip() and category.strip().lower() != "auto":
        return category.strip()
    for cat_name, pattern in CATEGORY_KEYWORDS:
        if pattern.search(merchant or ""):
            return cat_name
    return "Other"


def _stats_from_array(amounts: np.ndarray, sensitivity: SensitivityMode) -> dict:
    count = int(len(amounts))
    if count == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "upper_cutoff": 0.0,
        }

    mean_val = float(np.mean(amounts))
    std_val = float(np.std(amounts, ddof=0))
    median_val = float(np.median(amounts))
    q1 = float(np.percentile(amounts, 25))
    q3 = float(np.percentile(amounts, 75))
    iqr_val = float(q3 - q1)

    if sensitivity == "strict":
        upper_cutoff = median_val + 1.5 * iqr_val
        if iqr_val == 0 and median_val > 0:
            upper_cutoff = max(upper_cutoff, median_val * 1.2)
    else:
        upper_cutoff = mean_val + 2.0 * std_val
        if std_val == 0 and mean_val > 0:
            upper_cutoff = max(upper_cutoff, mean_val * 1.2)

    return {
        "count": count,
        "mean": round(mean_val, 2),
        "std": round(std_val, 2),
        "median": round(median_val, 2),
        "iqr": round(iqr_val, 2),
        "upper_cutoff": round(upper_cutoff, 2),
    }


def compute_category_thresholds(
    df: pd.DataFrame, sensitivity: SensitivityMode = "standard"
) -> dict[str, dict]:
    """Compute per-category statistical baselines and upper cutoffs."""
    stats: dict[str, dict] = {}
    if df.empty:
        return stats

    for cat, group in df.groupby("category"):
        amounts = group["amount"].to_numpy(dtype=float)
        base = _stats_from_array(amounts, sensitivity)
        stats[str(cat)] = {
            "category": str(cat),
            **base,
            "eligible": base["count"] >= 5,
            "max_all_time": round(float(np.max(amounts)), 2),
        }
    return stats


def annotate_outliers(
    df: pd.DataFrame, sensitivity: SensitivityMode = "standard"
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Annotate each transaction using leave-one-out category baselines when count >= 5."""
    annotated = df.copy()
    stats = compute_category_thresholds(annotated, sensitivity=sensitivity)
    if annotated.empty:
        annotated["is_outlier"] = []
        annotated["percent_above_avg"] = []
        annotated["threshold_used"] = []
        annotated["category_avg"] = []
        annotated["explanation"] = []
        return annotated, stats

    cat_arrays: dict[str, np.ndarray] = {}
    cat_positions: dict[int, tuple[str, int]] = {}
    for cat, group in annotated.groupby("category"):
        cat_str = str(cat)
        cat_arrays[cat_str] = group["amount"].to_numpy(dtype=float)
        for local_idx, df_idx in enumerate(group.index):
            cat_positions[df_idx] = (cat_str, local_idx)

    is_outlier_list: list[bool] = []
    pct_above_list: list[float] = []
    threshold_list: list[float] = []
    category_avg_list: list[float] = []
    explanation_list: list[str | None] = []

    for df_idx, row in annotated.iterrows():
        cat = str(row["category"])
        amt = float(row["amount"])
        cat_stat = stats.get(cat)
        if not cat_stat:
            is_outlier_list.append(False)
            pct_above_list.append(0.0)
            threshold_list.append(0.0)
            category_avg_list.append(0.0)
            explanation_list.append(None)
            continue

        arr = cat_arrays[cat]
        eligible = len(arr) >= 5
        if eligible:
            _, local_idx = cat_positions[df_idx]
            other = np.delete(arr, local_idx)
            ref_stats = _stats_from_array(other, sensitivity)
        else:
            ref_stats = cat_stat

        baseline = ref_stats["median"] if sensitivity == "strict" else ref_stats["mean"]
        ref_mean = ref_stats["mean"]
        cutoff = ref_stats["upper_cutoff"]

        pct_above = ((amt - ref_mean) / ref_mean * 100.0) if ref_mean > 0 else 0.0
        flagged = bool(eligible and amt > cutoff)

        if flagged:
            explanation = (
                f"₹{amt:,.0f} at {row['merchant']} is {round(pct_above)}% above your "
                f"{cat} average (₹{ref_mean:,.0f}, usual limit ₹{cutoff:,.0f})."
            )
        else:
            explanation = None

        is_outlier_list.append(flagged)
        pct_above_list.append(round(pct_above, 1))
        threshold_list.append(cutoff)
        category_avg_list.append(round(baseline, 2))
        explanation_list.append(explanation)

    annotated["is_outlier"] = is_outlier_list
    annotated["percent_above_avg"] = pct_above_list
    annotated["threshold_used"] = threshold_list
    annotated["category_avg"] = category_avg_list
    annotated["explanation"] = explanation_list
    return annotated, stats


def compute_budget_status(
    df: pd.DataFrame,
    monthly_budget: float,
    reference_date: dt.date | None = None,
) -> dict:
    today = reference_date or dt.date.today()
    days_elapsed = max(today.day, 1)
    days_in_month = calendar.monthrange(today.year, today.month)[1]

    if df.empty:
        return {
            "total_spend": 0.0,
            "daily_average": 0.0,
            "projected_month_end": 0.0,
            "budget_alert": False,
            "budget_message": None,
        }

    dt_series = pd.to_datetime(df["date"], errors="coerce")
    month_mask = (dt_series.dt.year == today.year) & (dt_series.dt.month == today.month)
    total_spend = float(df.loc[month_mask, "amount"].sum())
    daily_average = total_spend / days_elapsed
    projected_month_end = daily_average * days_in_month

    over_by = projected_month_end - float(monthly_budget)
    budget_alert = bool(total_spend > 0 and over_by > 0)
    budget_message = (
        f"Projected month-end spend (₹{projected_month_end:,.0f}) exceeds your "
        f"₹{monthly_budget:,.0f} budget by ₹{over_by:,.0f}."
        if budget_alert
        else None
    )

    return {
        "total_spend": round(total_spend, 2),
        "daily_average": round(daily_average, 2),
        "projected_month_end": round(projected_month_end, 2),
        "budget_alert": budget_alert,
        "budget_message": budget_message,
    }


def get_dashboard_payload(
    df: pd.DataFrame,
    sensitivity: SensitivityMode = "standard",
    reference_date: dt.date | None = None,
    monthly_budget: float = 15000.0,
) -> dict:
    today = reference_date or dt.date.today()
    annotated, all_stats = annotate_outliers(df, sensitivity=sensitivity)
    budget_info = compute_budget_status(df, monthly_budget, reference_date=today)

    if annotated.empty:
        return {
            "total_spend": 0.0,
            "daily_average": 0.0,
            "projected_month_end": 0.0,
            "monthly_budget": float(monthly_budget),
            "budget_alert": False,
            "budget_message": None,
            "month_label": today.strftime("%B %Y"),
            "days_elapsed": today.day,
            "days_in_month": calendar.monthrange(today.year, today.month)[1],
            "sensitivity": sensitivity,
            "categories": [],
            "weekly_trend": [],
            "outliers": [],
        }

    annotated["dt"] = pd.to_datetime(annotated["date"], errors="coerce")
    month_mask = (annotated["dt"].dt.year == today.year) & (annotated["dt"].dt.month == today.month)
    month_df = annotated.loc[month_mask].copy()

    total_spend = budget_info["total_spend"]
    days_elapsed = max(today.day, 1)
    days_in_month = calendar.monthrange(today.year, today.month)[1]

    categories_out: list[dict] = []
    month_totals_by_cat = month_df.groupby("category")["amount"].sum().to_dict()
    month_counts_by_cat = month_df.groupby("category")["amount"].count().to_dict()
    month_max_by_cat = month_df.groupby("category")["amount"].max().to_dict()

    for cat_name, stat in sorted(
        all_stats.items(), key=lambda kv: month_totals_by_cat.get(kv[0], 0.0), reverse=True
    ):
        cat_month_total = float(month_totals_by_cat.get(cat_name, 0.0))
        cat_month_count = int(month_counts_by_cat.get(cat_name, 0))
        cat_month_max = float(month_max_by_cat.get(cat_name, 0.0))
        if pd.isna(cat_month_max):
            cat_month_max = 0.0
        pct_of_total = (cat_month_total / total_spend * 100.0) if total_spend > 0 else 0.0
        categories_out.append(
            {
                "category": cat_name,
                "total": round(cat_month_total, 2),
                "count": cat_month_count,
                "percentage": round(pct_of_total, 1),
                "mean": stat["mean"],
                "std": stat["std"],
                "median": stat["median"],
                "iqr": stat["iqr"],
                "upper_cutoff": stat["upper_cutoff"],
                "max_transaction": round(cat_month_max if cat_month_max > 0 else stat["max_all_time"], 2),
                "eligible": stat["eligible"],
            }
        )

    valid_dt = annotated.dropna(subset=["dt"]).copy()
    weekly_series = (
        valid_dt.set_index("dt")["amount"]
        .resample("W-SUN")
        .sum()
        .tail(6)
    )
    weekly_trend = [
        {
            "label": idx.strftime("%d %b"),
            "week_end": idx.date().isoformat(),
            "total": round(float(val), 2),
        }
        for idx, val in weekly_series.items()
    ]

    month_outliers_df = (
        month_df.loc[month_df["is_outlier"]]
        .sort_values(["date", "amount"], ascending=[False, False])
    )
    outliers = [
        {
            "id": str(r["id"]),
            "date": str(r["date"]),
            "amount": round(float(r["amount"]), 2),
            "merchant": str(r["merchant"]),
            "category": str(r["category"]),
            "is_outlier": True,
            "percent_above_avg": float(r["percent_above_avg"]),
            "threshold_used": float(r["threshold_used"]),
            "category_avg": float(r["category_avg"]),
            "explanation": None if pd.isna(r["explanation"]) else str(r["explanation"]),
        }
        for _, r in month_outliers_df.iterrows()
    ]

    return {
        "total_spend": total_spend,
        "daily_average": budget_info["daily_average"],
        "projected_month_end": budget_info["projected_month_end"],
        "monthly_budget": float(monthly_budget),
        "budget_alert": budget_info["budget_alert"],
        "budget_message": budget_info["budget_message"],
        "month_label": today.strftime("%B %Y"),
        "days_elapsed": days_elapsed,
        "days_in_month": days_in_month,
        "sensitivity": sensitivity,
        "categories": categories_out,
        "weekly_trend": weekly_trend,
        "outliers": outliers,
    }


def get_transactions_payload(
    df: pd.DataFrame, limit: int = 30, sensitivity: SensitivityMode = "standard"
) -> list[dict]:
    annotated, _ = annotate_outliers(df, sensitivity=sensitivity)
    if annotated.empty:
        return []
    annotated["_order"] = np.arange(len(annotated))
    annotated = annotated.sort_values(["date", "_order"], ascending=[False, False]).head(limit)

    return [
        {
            "id": str(r["id"]),
            "date": str(r["date"]),
            "amount": round(float(r["amount"]), 2),
            "merchant": str(r["merchant"]),
            "category": str(r["category"]),
            "is_outlier": bool(r["is_outlier"]),
            "percent_above_avg": float(r["percent_above_avg"]),
            "threshold_used": float(r["threshold_used"]),
            "category_avg": float(r["category_avg"]),
            "explanation": None if pd.isna(r["explanation"]) else str(r["explanation"]),
        }
        for _, r in annotated.iterrows()
    ]
