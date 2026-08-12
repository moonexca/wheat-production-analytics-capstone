from pathlib import Path

import numpy as np

from src.modeling import (
    FEATURES,
    OUTCOME_DERIVED_FEATURES,
    TARGET,
    evaluate_models,
    load_data,
)


ROOT = Path(__file__).resolve().parents[1]


def test_feature_contract_excludes_target_and_derived_values():
    assert TARGET not in FEATURES
    assert not set(FEATURES).intersection(OUTCOME_DERIVED_FEATURES)


def test_models_return_finite_cross_validated_metrics():
    frame = load_data(ROOT / "wheat_production_data.xlsx").head(180)
    metrics = evaluate_models(frame, cv_splits=3)

    assert set(metrics["model"]) == {
        "Median baseline",
        "Ridge regression",
        "Random forest",
    }
    assert np.isfinite(metrics[["rmse_mean", "mae_mean", "r2_mean"]]).all().all()
