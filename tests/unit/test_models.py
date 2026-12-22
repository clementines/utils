import numpy as np
import pytest

from consulting_pipeline.models import evaluation, glm, inference, linear, logistic
from consulting_pipeline.timeseries.features import (
    DEFAULT_FEATURES,
    TARGET_BIG_MOVES,
    TARGET_FWD_VOL,
    TARGET_NEXT_RET,
    TARGET_UP,
    VOLATILITY_FEATURES,
    build_model_frame,
)


@pytest.fixture(scope="module")
def return_frame(modeling_data):
    return build_model_frame(modeling_data, DEFAULT_FEATURES, TARGET_NEXT_RET, ticker="ACME")


def test_walk_forward_trains_only_on_the_past(return_frame):
    result = evaluation.walk_forward_evaluate(
        return_frame, DEFAULT_FEATURES, TARGET_NEXT_RET,
        linear.linear_fit_predict, evaluation.zero_baseline, evaluation.regression_metrics, n_splits=4, gap=3,
    )
    assert len(result.folds) == 4
    assert (result.folds["train_end"] < result.folds["test_start"]).all()
    assert set(result.summary()["metric"]) == {"rmse", "mae", "r2"}
    assert np.isfinite(result.predictions["model"]).all()


def test_ols_with_newey_west_errors(return_frame):
    fitted = linear.fit_ols(inference.standardize(return_frame[DEFAULT_FEATURES]), return_frame[TARGET_NEXT_RET])
    table = inference.coefficient_table(fitted)
    assert fitted.cov_type == "HAC"
    assert table[["coef", "std_err", "p_value"]].notna().all().all()


def test_logistic_probabilities_and_metrics(modeling_data):
    frame = build_model_frame(modeling_data, DEFAULT_FEATURES, TARGET_UP, ticker="ACME")
    result = evaluation.walk_forward_evaluate(
        frame, DEFAULT_FEATURES, TARGET_UP,
        logistic.logistic_fit_predict, evaluation.train_mean_baseline, evaluation.classification_metrics, n_splits=3,
    )
    assert result.predictions["model"].between(0, 1).all()
    assert {"accuracy", "roc_auc", "brier", "log_loss"} <= set(result.metric_names)
    assert np.isfinite(inference.coefficient_table(logistic.fit_logit(frame[DEFAULT_FEATURES], frame[TARGET_UP]))["coef"]).all()


@pytest.mark.parametrize(
    ("family", "target"),
    [("gamma", TARGET_FWD_VOL), ("gaussian", TARGET_FWD_VOL), ("poisson", TARGET_BIG_MOVES)],
)
def test_glm_families_fit_and_predict(modeling_data, family, target):
    frame = build_model_frame(modeling_data, VOLATILITY_FEATURES, target, ticker="ACME")
    frame = frame[frame[target] > 0] if family == "gamma" else frame
    glm.check_target_for_family(frame[target], family)
    result = evaluation.walk_forward_evaluate(
        frame, VOLATILITY_FEATURES, target,
        glm.glm_fit_predict(family), evaluation.train_mean_baseline, evaluation.glm_metrics(family), n_splits=3, gap=5,
    )
    assert np.isfinite(result.predictions["model"]).all()
    if family != "gaussian":
        assert (result.predictions["model"] > 0).all()


def test_gamma_glm_beats_baseline_on_volatility(modeling_data):
    frame = build_model_frame(modeling_data, VOLATILITY_FEATURES, TARGET_FWD_VOL, ticker="ACME")
    result = evaluation.walk_forward_evaluate(
        frame, VOLATILITY_FEATURES, TARGET_FWD_VOL,
        glm.glm_fit_predict("gamma"), evaluation.train_mean_baseline, evaluation.glm_metrics("gamma"), gap=5,
    )
    summary = result.summary().set_index("metric")
    assert summary.loc["gamma_deviance", "better"] == "model"


def test_glm_rejects_unsuitable_target(modeling_data):
    frame = build_model_frame(modeling_data, DEFAULT_FEATURES, TARGET_NEXT_RET, ticker="ACME")
    with pytest.raises(ValueError, match="above zero"):
        glm.check_target_for_family(frame[TARGET_NEXT_RET], "gamma")


@pytest.mark.filterwarnings("ignore:The design matrix is poorly conditioned")
def test_vif_flags_duplicated_feature(return_frame):
    X = return_frame[["vol_21d", "log_ret"]].assign(vol_copy=return_frame["vol_21d"] * 2 + 1e-9 * np.arange(len(return_frame)))
    vif = inference.vif_table(X)
    assert vif.set_index("feature").loc["vol_copy", "overlap"] == "high"
