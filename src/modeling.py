"""Reproducible, leakage-safe yield modelling.

Only variables present in the source dataset before the target is calculated are
used as predictors. Outcome-derived ratios from the historical notebook are
intentionally excluded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Crop Yield (tons/ha)"

NUMERIC_FEATURES = (
    "Fertilizer Usage (kg/ha)",
    "Pest Infestation Level (%)",
    "Market Price per Ton ($)",
    "Production Cost ($/ha)",
    "Farmer Satisfaction Score",
)

CATEGORICAL_FEATURES = (
    "Region",
    "Weather Conditions",
    "Soil Type",
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

OUTCOME_DERIVED_FEATURES = frozenset(
    {
        "total_revenue_per_ha",
        "net_profit_per_ha",
        "cost_per_ton",
        "cost_per_ton_wins",
        "margin_per_ton",
        "margin_per_ton_wins",
        "roi_per_ton",
        "roi_per_ton_wins",
        "fertilizer_efficiency",
        "climate_efficiency",
        "pest_risk",
        "yield_group",
    }
)


def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the source workbook."""

    frame = pd.read_excel(path)
    required = set(FEATURES) | {TARGET}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if TARGET in FEATURES or set(FEATURES).intersection(OUTCOME_DERIVED_FEATURES):
        raise AssertionError("The feature set contains target-derived information")
    return frame.loc[:, [*FEATURES, TARGET]].dropna(subset=[TARGET]).copy()


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ]
    )


def model_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    """Return an interpretable baseline and two candidate regressors."""

    return {
        "Median baseline": Pipeline(
            [("prepare", _preprocessor()), ("model", DummyRegressor(strategy="median"))]
        ),
        "Ridge regression": Pipeline(
            [("prepare", _preprocessor()), ("model", Ridge(alpha=10.0))]
        ),
        "Random forest": Pipeline(
            [
                ("prepare", _preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        min_samples_leaf=4,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_models(
    frame: pd.DataFrame,
    *,
    cv_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate all candidates with shuffled K-fold cross-validation."""

    X = frame.loc[:, FEATURES]
    y = frame[TARGET]
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    rmse = make_scorer(root_mean_squared_error, greater_is_better=False)
    rows: list[dict[str, float | str]] = []

    for name, model in model_candidates(random_state).items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={"rmse": rmse, "r2": "r2", "mae": "neg_mean_absolute_error"},
            n_jobs=1,
        )
        rows.append(
            {
                "model": name,
                "rmse_mean": float(-scores["test_rmse"].mean()),
                "rmse_std": float(scores["test_rmse"].std()),
                "mae_mean": float(-scores["test_mae"].mean()),
                "r2_mean": float(scores["test_r2"].mean()),
                "r2_std": float(scores["test_r2"].std()),
            }
        )

    return pd.DataFrame(rows).sort_values("rmse_mean", ignore_index=True)


def save_results(metrics: pd.DataFrame, output_dir: str | Path) -> None:
    """Persist machine-readable metrics and a reviewer-friendly comparison."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(destination / "model_metrics.csv", index=False)

    ordered = metrics.sort_values("rmse_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(ordered["model"], ordered["rmse_mean"], xerr=ordered["rmse_std"])
    ax.set_title("Leakage-safe 5-fold CV: wheat yield")
    ax.set_xlabel("RMSE (tons/ha; lower is better)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination / "model_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="wheat_production_data.xlsx")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    frame = load_data(args.data)
    metrics = evaluate_models(frame)
    save_results(metrics, args.output_dir)
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
