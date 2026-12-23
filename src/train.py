"""
Canonical Production Training Pipeline for Telco Customer Churn.

Executes stateless cleaning & Parquet export, stratified split, domain feature
engineering via src.transformers.TelcoFeatureEngineer, 5-fold CV feature ablation,
Optuna TPE tuning, OOF probability calibration audit, unit-economics threshold
optimization, holdout evaluation, TreeSHAP global attribution, PSI baselines,
and synchronous serialization of model and governance artifacts.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Optional
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.services.economics import (
    DEFAULT_ECONOMICS,
    compute_customer_specific_ev_profit,
    compute_portfolio_profit,
)
from src.services.inference_service import PlattCalibrator
from src.transformers import TelcoFeatureEngineer

optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
DATA_CSV_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DATA_PARQUET_PATH = Path("data/telco_churn.parquet")
MODEL_OUTPUT_PATH = Path("models/telco_churn_lgbm_pipeline.joblib")
REPORT_OUTPUT_PATH = Path("models/model_governance_report.json")

ALL_NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices",
    "AverageMonthlyCost",
    "MonthlyChargesRatio",
]
PRUNED_EXCLUDE_COLS = {"TotalCharges", "TenureGroup"}
PSI_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
PSI_CATEGORICAL_COLS = ["Contract", "InternetService", "PaymentMethod"]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins over [0, 1]."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_t)
    if n == 0:
        return 0.0

    ece = 0.0
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return float(ece)


def compute_reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict[str, list[Any]]:
    """Compute 10-bin reliability diagram data omitting empty bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    prob_true: list[float] = []
    prob_pred: list[float] = []
    counts: list[int] = []
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        cnt = int(np.sum(mask))
        if cnt > 0:
            prob_true.append(round(float(np.mean(y_t[mask])), 6))
            prob_pred.append(round(float(np.mean(y_p[mask])), 6))
            counts.append(cnt)

    return {
        "n_bins": n_bins,
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "count": counts,
    }


def load_and_export_clean_data(
    csv_path: Path = DATA_CSV_PATH,
    parquet_path: Path = DATA_PARQUET_PATH,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Load raw IBM Telco CSV, apply stateless cleaning (coerce TotalCharges blanks
    to NaN, map Churn Yes->1/No->0), export clean Parquet preserving customerID,
    and return (X, y) for modeling.
    """
    df_raw = pd.read_csv(csv_path)
    df_clean = df_raw.copy()
    df_clean["TotalCharges"] = pd.to_numeric(
        df_clean["TotalCharges"].replace(r"^\s*$", np.nan, regex=True),
        errors="coerce",
    )
    df_clean["Churn"] = df_clean["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(parquet_path, index=False, engine="pyarrow")

    X = df_clean.drop(columns=["customerID", "Churn"])
    y = df_clean["Churn"].to_numpy(dtype=int)
    return X, y


def get_feature_columns(
    X_sample: pd.DataFrame, feature_set: str
) -> tuple[list[str], list[str]]:
    """Derive numeric and categorical column lists dynamically from TelcoFeatureEngineer."""
    fe_cols = list(TelcoFeatureEngineer().fit_transform(X_sample.head(10)).columns)
    exclude = PRUNED_EXCLUDE_COLS if feature_set == "pruned" else set()
    num_cols = [c for c in ALL_NUMERIC_COLS if c in fe_cols and c not in exclude]
    cat_cols = [c for c in fe_cols if c not in ALL_NUMERIC_COLS and c not in exclude]
    return num_cols, cat_cols


def build_pipeline(
    X_sample: pd.DataFrame,
    feature_set: str = "full",
    lgbm_params: Optional[dict[str, Any]] = None,
) -> Pipeline:
    """Assemble leak-free LightGBM pipeline without StandardScaler."""
    num_cols, cat_cols = get_feature_columns(X_sample, feature_set)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(drop=None, sparse_output=False, handle_unknown="ignore"),
                cat_cols,
            ),
        ]
    )

    params: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "verbose": -1,
        "n_jobs": 1,
    }
    if lgbm_params:
        params.update(lgbm_params)

    return Pipeline(
        steps=[
            ("fe", TelcoFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", lgb.LGBMClassifier(**params)),
        ]
    )


def run_feature_ablation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compare full vs pruned feature sets on 5-fold Stratified CV ROC-AUC and Brier."""
    results: dict[str, Any] = {}
    for fs in ("full", "pruned"):
        pipe = build_pipeline(X_train, feature_set=fs)
        num_cols, cat_cols = get_feature_columns(X_train, fs)
        fold_aucs: list[float] = []
        fold_briers: list[float] = []
        oof_probs = np.zeros(len(X_train), dtype=float)

        for tr_idx, va_idx in cv.split(X_train, y_train):
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            va_probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_probs[va_idx] = va_probs
            fold_aucs.append(float(roc_auc_score(y_train[va_idx], va_probs)))
            fold_briers.append(float(brier_score_loss(y_train[va_idx], va_probs)))

        results[fs] = {
            "num_features_count": len(num_cols),
            "cat_features_count": len(cat_cols),
            "excluded_features": sorted(PRUNED_EXCLUDE_COLS) if fs == "pruned" else [],
            "mean_roc_auc": round(float(np.mean(fold_aucs)), 6),
            "std_roc_auc": round(float(np.std(fold_aucs)), 6),
            "oof_roc_auc": round(float(roc_auc_score(y_train, oof_probs)), 6),
            "brier_score": round(float(brier_score_loss(y_train, oof_probs)), 6),
            "mean_fold_brier": round(float(np.mean(fold_briers)), 6),
            "log_loss": round(float(log_loss(y_train, np.clip(oof_probs, 1e-6, 1 - 1e-6))), 6),
            "fold_roc_aucs": [round(a, 6) for a in fold_aucs],
        }

    auc_diff = results["full"]["mean_roc_auc"] - results["pruned"]["mean_roc_auc"]
    pruned_wins = (auc_diff <= 0.002) and (
        results["pruned"]["brier_score"] <= results["full"]["brier_score"]
    )
    winner = "pruned" if pruned_wins else "full"

    return {
        "rule": "Select 'pruned' if ROC-AUC within 0.002 of 'full' AND Brier Score <= 'full'; else 'full'.",
        "auc_drop_full_minus_pruned": round(float(auc_diff), 6),
        "full": results["full"],
        "pruned": results["pruned"],
        "winner": winner,
    }


def run_optuna_tuning(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: StratifiedKFold,
    feature_set: str,
    n_trials: int = 25,
) -> tuple[dict[str, Any], float]:
    """Tune LightGBM hyperparameters with Optuna TPE on 5-fold Stratified CV ROC-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 50),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        pipe = build_pipeline(X_train, feature_set=feature_set, lgbm_params=params)
        scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1
        )
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, timeout=180)
    best_params = dict(study.best_params)
    best_params["subsample_freq"] = 1
    return best_params, float(study.best_value)


def _calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": round(float(brier_score_loss(y_true, p)), 6),
        "log_loss": round(float(log_loss(y_true, p)), 6),
        "ece": round(compute_ece(y_true, p, n_bins=10), 6),
    }


def run_calibration_audit(
    oof_raw_probs: np.ndarray,
    y_train: np.ndarray,
) -> tuple[Optional[Any], str, np.ndarray, dict[str, Any]]:
    """
    Evaluate raw vs Platt vs Isotonic calibration using inner 5-fold CV on OOF
    predictions to avoid optimism. Only persist a calibrator if it improves OOF
    Brier Score over raw by > 0.001.
    """
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    platt_oof = np.zeros_like(oof_raw_probs, dtype=float)
    iso_oof = np.zeros_like(oof_raw_probs, dtype=float)

    for tr_idx, va_idx in inner_cv.split(oof_raw_probs.reshape(-1, 1), y_train):
        p_tr, p_va = oof_raw_probs[tr_idx], oof_raw_probs[va_idx]
        y_tr = y_train[tr_idx]

        platt = PlattCalibrator()
        platt.fit(p_tr, y_tr)
        platt_oof[va_idx] = platt.predict(p_va)

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_tr, y_tr)
        iso_oof[va_idx] = np.clip(iso.predict(p_va), 0.0, 1.0)

    raw_metrics = _calibration_metrics(y_train, oof_raw_probs)
    platt_metrics = _calibration_metrics(y_train, platt_oof)
    iso_metrics = _calibration_metrics(y_train, iso_oof)

    candidates = {
        "platt": (platt_metrics["brier_score"], platt_oof),
        "isotonic": (iso_metrics["brier_score"], iso_oof),
    }
    best_cal_name = min(candidates, key=lambda k: candidates[k][0])
    best_cal_brier, best_cal_oof = candidates[best_cal_name]
    brier_improvement = float(raw_metrics["brier_score"] - best_cal_brier)

    if brier_improvement > 0.001:
        if best_cal_name == "platt":
            calibrator: Any = PlattCalibrator().fit(oof_raw_probs, y_train)
        else:
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(
                oof_raw_probs, y_train
            )
        selected_method = best_cal_name
        selected_oof_probs = best_cal_oof
    else:
        calibrator = None
        selected_method = "none"
        selected_oof_probs = oof_raw_probs

    audit = {
        "selection_rule": "Persist best post-hoc calibrator if inner-5-fold OOF Brier improvement over raw > 0.001; else keep raw probabilities.",
        "evaluation_protocol": "Inner 5-fold StratifiedKFold CV on X_train OOF raw probabilities.",
        "raw": raw_metrics,
        "platt": platt_metrics,
        "isotonic": iso_metrics,
        "best_candidate": best_cal_name,
        "brier_improvement_over_raw": round(brier_improvement, 6),
        "selected_method": selected_method,
        "calibrator_persisted": calibrator is not None,
    }
    return calibrator, selected_method, selected_oof_probs, audit


def evaluate_threshold_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    monthly_charges: np.ndarray,
    threshold_grid: np.ndarray,
) -> dict[str, list[Any]]:
    """Sweep decision thresholds and store portfolio & classification curves."""
    keys = (
        "thresholds",
        "net_profit",
        "total_cost",
        "total_saved_margin",
        "recall",
        "precision",
        "f1",
        "roi_multiple",
        "intervened_count",
        "tp",
        "fp",
        "fn",
        "tn",
    )
    curve: dict[str, list[Any]] = {k: [] for k in keys}
    for th in threshold_grid:
        m = compute_portfolio_profit(y_true, probs, monthly_charges, float(th), DEFAULT_ECONOMICS)
        curve["thresholds"].append(round(float(th), 4))
        curve["net_profit"].append(float(m["net_profit"]))
        curve["total_cost"].append(float(m["total_cost"]))
        curve["total_saved_margin"].append(float(m["total_saved_margin"]))
        curve["recall"].append(round(float(m["recall"]), 6))
        curve["precision"].append(round(float(m["precision"]), 6))
        curve["f1"].append(round(float(m["f1"]), 6))
        curve["roi_multiple"].append(round(float(m["roi_multiple"]), 6))
        curve["intervened_count"].append(int(m["intervened_count"]))
        curve["tp"].append(int(m["tp"]))
        curve["fp"].append(int(m["fp"]))
        curve["fn"].append(int(m["fn"]))
        curve["tn"].append(int(m["tn"]))
    return curve


def compute_global_shap_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    cat_cols: list[str],
) -> dict[str, Any]:
    """
    Compute global TreeSHAP importance aggregated across one-hot encoded columns
    back to parent features via additive per-sample summation: mean(|sum_j SHAP_j|).
    """
    fe_step = pipeline.named_steps["fe"]
    prep_step = pipeline.named_steps["preprocessor"]
    clf_step = pipeline.named_steps["classifier"]

    X_fe = fe_step.transform(X_test)
    X_trans = prep_step.transform(X_fe)
    feature_names = list(prep_step.get_feature_names_out())

    explainer = shap.TreeExplainer(clf_step)
    sv_raw = np.asarray(explainer(X_trans).values, dtype=float)
    if sv_raw.ndim == 3:
        sv = sv_raw[:, :, 1]
    else:
        sv = sv_raw

    sorted_cats = sorted(cat_cols, key=len, reverse=True)
    parent_groups: dict[str, list[int]] = {}
    for idx, name in enumerate(feature_names):
        if name.startswith("num__"):
            parent = name[len("num__") :]
        elif name.startswith("cat__"):
            remainder = name[len("cat__") :]
            parent = next(
                (col for col in sorted_cats if remainder.startswith(col + "_")),
                remainder.split("_", 1)[0],
            )
        else:
            parent = name
        parent_groups.setdefault(parent, []).append(idx)

    items: list[dict[str, Any]] = []
    for parent, idxs in parent_groups.items():
        agg_sv = np.sum(sv[:, idxs], axis=1)
        mean_abs = float(np.mean(np.abs(agg_sv)))
        items.append(
            {
                "feature": parent,
                "mean_abs_shap": round(mean_abs, 6),
                "num_encoded_cols": len(idxs),
            }
        )

    items.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank

    return {
        "aggregation_method": "mean_abs_sum_per_sample",
        "sample_size": int(len(X_test)),
        "encoded_feature_count": len(feature_names),
        "parent_feature_count": len(items),
        "features": items,
    }


def compute_baseline_distributions(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute reference training distributions for PSI drift monitoring."""
    baselines: dict[str, Any] = {}

    for col in PSI_NUMERIC_COLS:
        if col not in X_train.columns:
            continue
        vals = pd.to_numeric(X_train[col], errors="coerce").dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 11)))
        counts, hist_edges = np.histogram(vals, bins=edges)
        proportions = counts.astype(float) / float(np.sum(counts))
        baselines[col] = {
            "type": "numeric",
            "bin_edges": [round(float(x), 6) for x in hist_edges],
            "proportions": [round(float(p), 6) for p in proportions],
            "sample_size": int(len(vals)),
        }

    for col in PSI_CATEGORICAL_COLS:
        if col not in X_train.columns:
            continue
        series = X_train[col].dropna().astype(str)
        vc = series.value_counts(normalize=True)
        baselines[col] = {
            "type": "categorical",
            "proportions": {str(k): round(float(v), 6) for k, v in vc.items()},
            "sample_size": int(len(series)),
        }

    return baselines


def main() -> None:
    trained_at_utc = datetime.now(timezone.utc).isoformat()
    print("[1/8] Loading CSV and exporting clean Parquet...")
    X, y = load_and_export_clean_data(DATA_CSV_PATH, DATA_PARQUET_PATH)
    print(f"      Rows: {len(X)} | Features: {X.shape[1]} | Churn rate: {y.mean():.4f}")
    print(f"      Parquet exported: {DATA_PARQUET_PATH}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("[2/8] Running 5-fold CV feature ablation (full vs pruned)...")
    ablation = run_feature_ablation(X_train, y_train, cv)
    winning_feature_set = ablation["winner"]
    print(
        f"      full AUC={ablation['full']['mean_roc_auc']:.4f} Brier={ablation['full']['brier_score']:.4f} | "
        f"pruned AUC={ablation['pruned']['mean_roc_auc']:.4f} Brier={ablation['pruned']['brier_score']:.4f} | "
        f"winner={winning_feature_set}"
    )

    print(f"[3/8] Running Optuna TPE tuning (25 trials) on '{winning_feature_set}'...")
    best_params, best_cv_auc = run_optuna_tuning(
        X_train, y_train, cv, feature_set=winning_feature_set, n_trials=25
    )
    print(f"      Best CV ROC-AUC: {best_cv_auc:.4f}")
    print(f"      Best params: {best_params}")

    final_pipeline = build_pipeline(
        X_train, feature_set=winning_feature_set, lgbm_params=best_params
    )
    final_pipeline.fit(X_train, y_train)

    print("[4/8] Running 5-fold OOF probability calibration audit...")
    oof_raw_probs = cross_val_predict(
        build_pipeline(X_train, feature_set=winning_feature_set, lgbm_params=best_params),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    calibrator, calibration_method, oof_probs_calibrated, calibration_audit = (
        run_calibration_audit(oof_raw_probs, y_train)
    )
    print(
        f"      OOF Brier raw={calibration_audit['raw']['brier_score']:.5f} "
        f"platt={calibration_audit['platt']['brier_score']:.5f} "
        f"isotonic={calibration_audit['isotonic']['brier_score']:.5f} | "
        f"selected={calibration_method}"
    )

    print("[5/8] Optimizing global threshold on OOF predictions...")
    threshold_grid = np.round(np.linspace(0.05, 0.90, 86), 4)
    train_charges = X_train["MonthlyCharges"].to_numpy(dtype=float)
    oof_curve = evaluate_threshold_curve(
        y_train, oof_probs_calibrated, train_charges, threshold_grid
    )
    best_oof_idx = int(np.argmax(oof_curve["net_profit"]))
    optimal_threshold = float(oof_curve["thresholds"][best_oof_idx])
    print(
        f"      Optimal OOF threshold: {optimal_threshold:.2f} | "
        f"OOF Net Profit: ${oof_curve['net_profit'][best_oof_idx]:,.2f} | "
        f"Intervened: {oof_curve['intervened_count'][best_oof_idx]}/{len(X_train)} "
        f"({oof_curve['intervened_count'][best_oof_idx] / len(X_train) * 100:.1f}%)"
    )

    print("[6/8] Evaluating holdout test set, ROC, reliability & learning curves...")
    test_raw_probs = final_pipeline.predict_proba(X_test)[:, 1]
    if calibrator is not None:
        test_probs = np.clip(np.asarray(calibrator.predict(test_raw_probs), dtype=float), 0.0, 1.0)
    else:
        test_probs = np.clip(np.asarray(test_raw_probs, dtype=float), 0.0, 1.0)

    test_charges = X_test["MonthlyCharges"].to_numpy(dtype=float)
    holdout_curve = evaluate_threshold_curve(
        y_test, test_probs, test_charges, threshold_grid
    )

    test_auc = float(roc_auc_score(y_test, test_probs))
    pr_auc = float(average_precision_score(y_test, test_probs))
    test_brier = float(brier_score_loss(y_test, test_probs))
    test_log_loss = float(log_loss(y_test, np.clip(test_probs, 1e-6, 1.0 - 1e-6)))
    test_ece = compute_ece(y_test, test_probs, n_bins=10)

    raw_test_brier = float(brier_score_loss(y_test, test_raw_probs))
    raw_test_log_loss = float(log_loss(y_test, np.clip(test_raw_probs, 1e-6, 1.0 - 1e-6)))
    raw_test_ece = compute_ece(y_test, test_raw_probs, n_bins=10)

    policy_default = compute_portfolio_profit(
        y_test, test_probs, test_charges, 0.50, DEFAULT_ECONOMICS
    )
    policy_optimal = compute_portfolio_profit(
        y_test, test_probs, test_charges, optimal_threshold, DEFAULT_ECONOMICS
    )
    policy_ev = compute_customer_specific_ev_profit(
        y_test, test_probs, test_charges, DEFAULT_ECONOMICS
    )

    fpr, tpr, _ = roc_curve(y_test, test_probs)
    sample_idxs = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int))
    roc_data = {
        "fpr": [round(float(fpr[i]), 6) for i in sample_idxs],
        "tpr": [round(float(tpr[i]), 6) for i in sample_idxs],
        "auc": round(test_auc, 6),
    }

    reliability_data = compute_reliability_curve(y_test, test_probs, n_bins=10)

    lc_pipe = build_pipeline(
        X_train, feature_set=winning_feature_set, lgbm_params=best_params
    )
    lc_sizes, lc_train_scores, lc_val_scores = learning_curve(
        lc_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.15, 1.0, 6),
        n_jobs=1,
    )
    learning_curve_data = {
        "metric": "roc_auc",
        "cv_folds": 5,
        "train_sizes": [int(s) for s in lc_sizes],
        "train_mean": [round(float(x), 6) for x in np.mean(lc_train_scores, axis=1)],
        "train_std": [round(float(x), 6) for x in np.std(lc_train_scores, axis=1)],
        "val_mean": [round(float(x), 6) for x in np.mean(lc_val_scores, axis=1)],
        "val_std": [round(float(x), 6) for x in np.std(lc_val_scores, axis=1)],
    }

    print("[7/8] Computing global aggregated SHAP and PSI baselines...")
    _, cat_cols = get_feature_columns(X_train, winning_feature_set)
    global_shap = compute_global_shap_importance(final_pipeline, X_test, cat_cols)
    baseline_distributions = compute_baseline_distributions(X_train)

    economics_dict = asdict(DEFAULT_ECONOMICS)
    oof_intervene_rate = oof_curve["intervened_count"][best_oof_idx] / len(X_train)
    holdout_intervene_rate = policy_optimal["intervened_count"] / len(X_test)

    degenerate_flags: list[str] = []
    if optimal_threshold <= 0.05:
        degenerate_flags.append(f"optimal_threshold={optimal_threshold} <= 0.05")
    if oof_intervene_rate > 0.85:
        degenerate_flags.append(f"oof_intervene_rate={oof_intervene_rate:.3f} > 0.85")
    if holdout_intervene_rate > 0.85:
        degenerate_flags.append(f"holdout_intervene_rate={holdout_intervene_rate:.3f} > 0.85")
    if policy_optimal["net_profit"] < 0:
        degenerate_flags.append(f"holdout_net_profit={policy_optimal['net_profit']} < 0")

    metadata = {
        "model_name": "Telco Churn Predictive Pipeline",
        "model_version": "v2.2",
        "algorithm": "LightGBM Classifier",
        "feature_set": winning_feature_set,
        "encoded_feature_count": global_shap["encoded_feature_count"],
        "cv_auc": round(best_cv_auc, 6),
        "test_auc": round(test_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "brier_score": round(test_brier, 6),
        "raw_brier_score": round(raw_test_brier, 6),
        "log_loss": round(test_log_loss, 6),
        "raw_log_loss": round(raw_test_log_loss, 6),
        "ece": round(test_ece, 6),
        "raw_ece": round(raw_test_ece, 6),
        "optimal_threshold": round(optimal_threshold, 4),
        "f1_optimal": round(float(policy_optimal["f1"]), 6),
        "calibration_method": calibration_method,
        "best_params": best_params,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "trained_at_utc": trained_at_utc,
        "degenerate_flags": degenerate_flags,
    }

    confusion_matrices = {
        "default_050": {
            "threshold": 0.50,
            "tp": policy_default["tp"],
            "fp": policy_default["fp"],
            "fn": policy_default["fn"],
            "tn": policy_default["tn"],
        },
        "optimal_global": {
            "threshold": round(optimal_threshold, 4),
            "tp": policy_optimal["tp"],
            "fp": policy_optimal["fp"],
            "fn": policy_optimal["fn"],
            "tn": policy_optimal["tn"],
        },
    }

    report = {
        "metadata": metadata,
        "economics_config": economics_dict,
        "metrics": {
            "cv_auc": metadata["cv_auc"],
            "test_auc": metadata["test_auc"],
            "pr_auc": metadata["pr_auc"],
            "brier_score": metadata["brier_score"],
            "raw_brier_score": metadata["raw_brier_score"],
            "log_loss": metadata["log_loss"],
            "raw_log_loss": metadata["raw_log_loss"],
            "ece": metadata["ece"],
            "raw_ece": metadata["raw_ece"],
            "optimal_threshold": metadata["optimal_threshold"],
            "f1_optimal": metadata["f1_optimal"],
        },
        "feature_ablation": ablation,
        "calibration_audit": calibration_audit,
        "learning_curve": learning_curve_data,
        "threshold_curves": {
            "oof": oof_curve,
            "holdout": holdout_curve,
        },
        "policies": {
            "default_050": policy_default,
            "optimal_global": policy_optimal,
            "customer_specific_ev": policy_ev,
        },
        "confusion_matrices": confusion_matrices,
        "roc_curve": roc_data,
        "reliability_curve": reliability_data,
        "global_shap": global_shap,
        "baseline_distributions": baseline_distributions,
    }

    print("[8/8] Serializing model bundle and governance report...")
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "calibrator": calibrator,
            "optimal_threshold": float(optimal_threshold),
            "economics_config": economics_dict,
            "metadata": metadata,
        },
        MODEL_OUTPUT_PATH,
    )

    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_OUTPUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)

    print(f"      Model saved : {MODEL_OUTPUT_PATH}")
    print(f"      Report saved: {REPORT_OUTPUT_PATH}")
    print(
        f"      Holdout ROC-AUC={test_auc:.4f} | PR-AUC={pr_auc:.4f} | "
        f"Brier={test_brier:.5f} (raw={raw_test_brier:.5f}) | ECE={test_ece:.5f}"
    )
    print(
        f"      Holdout Net Profit — Default 0.50: ${policy_default['net_profit']:,.2f} | "
        f"Optimal {optimal_threshold:.2f}: ${policy_optimal['net_profit']:,.2f} | "
        f"Customer-Specific EV: ${policy_ev['net_profit']:,.2f}"
    )
    if degenerate_flags:
        print(f"      [WARNING] Degenerate checks triggered: {degenerate_flags}")


if __name__ == "__main__":
    main()
