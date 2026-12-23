"""
Governance & Monitoring Service for Telco Churn Platform.
Loads the persisted model governance report, serves threshold-indexed metrics,
and computes Population Stability Index (PSI) drift against training baselines.
"""

import json
from pathlib import Path
from typing import Any, Optional, Union
import numpy as np
import pandas as pd


_DEFAULT_REPORT_PATH = "models/model_governance_report.json"


def _drift_status(psi_value: float) -> str:
    if psi_value < 0.10:
        return "LOW_DRIFT"
    if psi_value < 0.25:
        return "MODERATE_DRIFT"
    return "HIGH_DRIFT"


def _compute_psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.where(expected <= 0.0, eps, expected)
    a = np.where(actual <= 0.0, eps, actual)
    e = e / np.sum(e)
    a = a / np.sum(a)
    return float(np.sum((a - e) * np.log(a / e)))


class GovernanceService:
    """Reads governance artifacts and evaluates thresholds and feature drift."""

    def __init__(self, report_path: Union[str, Path] = _DEFAULT_REPORT_PATH):
        self.report_path = Path(report_path)
        self._report: dict[str, Any] = {}
        self.load_report()

    @property
    def report(self) -> dict[str, Any]:
        return self._report

    def load_report(self) -> dict[str, Any]:
        if not self.report_path.exists():
            raise FileNotFoundError(
                f"Governance report not found at: {self.report_path.resolve()}"
            )
        with self.report_path.open("r", encoding="utf-8") as fh:
            self._report = json.load(fh)
        return self._report

    def get_metrics_at_threshold(
        self, threshold: float, source: str = "holdout"
    ) -> dict[str, Any]:
        """
        Look up the nearest evaluated threshold point from threshold_curves[source]
        and return metrics along with deltas relative to the default 0.50 threshold.
        """
        curves = self._report.get("threshold_curves", {})
        if source not in curves:
            raise ValueError(
                f"Unknown threshold curve source '{source}'. Available: {list(curves.keys())}"
            )
        curve = curves[source]
        thresholds = np.asarray(curve["thresholds"], dtype=float)
        if len(thresholds) == 0:
            raise ValueError(f"Threshold curve '{source}' is empty.")

        idx = int(np.argmin(np.abs(thresholds - float(threshold))))
        default_idx = int(np.argmin(np.abs(thresholds - 0.50)))

        net_profit = float(curve["net_profit"][idx])
        recall = float(curve["recall"][idx])
        default_profit = float(curve["net_profit"][default_idx])
        default_recall = float(curve["recall"][default_idx])

        result: dict[str, Any] = {
            "source": source,
            "threshold": float(curve["thresholds"][idx]),
            "net_profit": round(net_profit, 2),
            "recall": recall,
            "precision": float(curve["precision"][idx]),
            "f1": float(curve["f1"][idx]),
            "roi_multiple": float(curve["roi_multiple"][idx]),
            "intervened_count": int(curve["intervened_count"][idx]),
            "delta_profit_vs_default": round(net_profit - default_profit, 2),
            "delta_recall_vs_default": round(recall - default_recall, 4),
            "optimal_threshold": float(
                self._report.get("metadata", {}).get("optimal_threshold", 0.18)
            ),
        }

        for optional_key in ("total_cost", "total_saved_margin", "tp", "fp", "fn", "tn"):
            if optional_key in curve and len(curve[optional_key]) > idx:
                val = curve[optional_key][idx]
                result[optional_key] = (
                    int(val) if optional_key in ("tp", "fp", "fn", "tn") else float(val)
                )

        return result

    def compute_psi_drift(self, batch_df: pd.DataFrame) -> dict[str, Any]:
        """
        Compute Population Stability Index (PSI) for each tracked feature in
        baseline_distributions using eps=1e-4 smoothing.
        """
        baseline = self._report.get("baseline_distributions", {})
        features: list[dict[str, Any]] = []
        eps = 1e-4

        for feat_name, spec in baseline.items():
            if not isinstance(batch_df, pd.DataFrame) or feat_name not in batch_df.columns:
                continue
            feat_type = str(spec.get("type", "numeric"))

            if feat_type == "numeric":
                vals = pd.to_numeric(batch_df[feat_name], errors="coerce").dropna().to_numpy(dtype=float)
                sample_size = int(len(vals))
                if sample_size == 0:
                    features.append(
                        {
                            "feature": feat_name,
                            "type": "numeric",
                            "psi": 0.0,
                            "status": "LOW_DRIFT",
                            "sample_size": 0,
                        }
                    )
                    continue
                bin_edges = np.asarray(spec["bin_edges"], dtype=float).copy()
                if len(bin_edges) < 2:
                    continue
                # Expand outer boundaries so unseen min/max values fall into edge bins
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                counts, _ = np.histogram(vals, bins=bin_edges)
                actual_p = counts.astype(float) / float(sample_size)
                expected_p = np.asarray(spec["proportions"], dtype=float)
                psi_val = _compute_psi(expected_p, actual_p, eps=eps)
            else:
                series = batch_df[feat_name].dropna().astype(str)
                sample_size = int(len(series))
                if sample_size == 0:
                    features.append(
                        {
                            "feature": feat_name,
                            "type": "categorical",
                            "psi": 0.0,
                            "status": "LOW_DRIFT",
                            "sample_size": 0,
                        }
                    )
                    continue
                expected_map = {
                    str(k): float(v) for k, v in spec.get("proportions", {}).items()
                }
                actual_counts = series.value_counts()
                all_cats = sorted(set(expected_map.keys()) | set(actual_counts.index.astype(str)))
                expected_p = np.array([expected_map.get(c, 0.0) for c in all_cats], dtype=float)
                actual_p = np.array(
                    [float(actual_counts.get(c, 0)) / float(sample_size) for c in all_cats],
                    dtype=float,
                )
                psi_val = _compute_psi(expected_p, actual_p, eps=eps)

            psi_rounded = round(psi_val, 4)
            features.append(
                {
                    "feature": feat_name,
                    "type": feat_type,
                    "psi": psi_rounded,
                    "status": _drift_status(psi_rounded),
                    "sample_size": sample_size,
                }
            )

        max_psi = round(max((f["psi"] for f in features), default=0.0), 4)
        return {
            "features": features,
            "max_psi": max_psi,
            "overall_status": _drift_status(max_psi),
            "tracked_rows": int(len(batch_df)) if isinstance(batch_df, pd.DataFrame) else 0,
        }


_governance_service: Optional[GovernanceService] = None


def get_governance_service(
    report_path: Union[str, Path] = _DEFAULT_REPORT_PATH,
) -> GovernanceService:
    global _governance_service
    resolved = Path(report_path).resolve()
    if _governance_service is None or _governance_service.report_path.resolve() != resolved:
        _governance_service = GovernanceService(report_path=report_path)
    return _governance_service
