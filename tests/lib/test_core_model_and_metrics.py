"""Regression tests for OpenlayerModel, MetricRunner/BaseMetric, and json_serialize.

Covers pandas DataFrame batch execution, NumPy / scikit-learn scalar & array JSON
serialization, non-finite float handling, duplicate DataFrame indexes, **kwargs
tabular models, and JSON dataset metric exports.
"""

# pyright: basic, reportMissingImports=false

from __future__ import annotations

import json
from typing import Any, List
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from openlayer.lib.utils import json_serialize
from openlayer.lib.core.metrics import Dataset, BaseMetric, MetricReturn, MetricRunner
from openlayer.lib.core.base_model import RunReturn, OpenlayerModel


class _KwargsTabularModel(OpenlayerModel):
    """Tabular classifier style model accepting arbitrary feature columns via **kwargs."""

    def __init__(self, feature_cols: List[str]) -> None:
        self.feature_cols = feature_cols

    def run(self, **kwargs: Any) -> RunReturn:
        vec = np.array([float(kwargs[c]) for c in self.feature_cols], dtype=np.float64)
        prob_pos = float(1.0 / (1.0 + np.exp(-vec.sum())))
        probs = np.array([1.0 - prob_pos, prob_pos], dtype=np.float32)
        pred_label = np.int64(prob_pos >= 0.5)
        return RunReturn(
            output=probs,
            other_fields={"predicted_label": pred_label},
        )


class _ExplicitParamModel(OpenlayerModel):
    def run(self, x1: float, x2: float) -> RunReturn:  # type: ignore[override]
        return RunReturn(output=np.float64(x1 + x2))


class _CustomNumpyMetric(BaseMetric):
    def get_key(self) -> str:
        return "numpy_f1_metric"

    def compute_on_dataset(self, dataset: Dataset) -> MetricReturn:
        preds = np.asarray(dataset.df["predicted_label"], dtype=np.int64)
        targets = np.asarray(dataset.df["label"], dtype=np.int64)
        correct = preds == targets
        dataset.df["is_correct"] = correct
        tp = np.sum((preds == 1) & (targets == 1))
        cm = np.array(
            [
                [np.sum((preds == 0) & (targets == 0)), np.sum((preds == 1) & (targets == 0))],
                [np.sum((preds == 0) & (targets == 1)), tp],
            ],
            dtype=np.int64,
        )
        return MetricReturn(
            value=np.float64(correct.mean()),
            meta={
                "tp": tp,
                "all_correct": np.bool_(correct.all()),
                "confusion_matrix": cm,
                "undefined_ratio": np.float64("nan"),
            },
            added_cols={"is_correct"},
        )


def test_json_serialize_handles_numpy_pandas_and_non_finite_values() -> None:
    payload = {
        "int64": np.int64(42),
        "float32": np.float32(0.25),
        "bool_": np.bool_(True),
        "nan_val": np.float64("nan"),
        "inf_val": float("inf"),
        "pd_na": pd.NA,
        "probs": np.array([[0.25, 0.75], [0.5, float("nan")]], dtype=np.float64),
    }

    serialized = json_serialize(payload)
    dumped = json.dumps(serialized, allow_nan=False)
    loaded = json.loads(dumped)

    assert loaded == {
        "int64": 42,
        "float32": 0.25,
        "bool_": True,
        "nan_val": None,
        "inf_val": None,
        "pd_na": None,
        "probs": [[0.25, 0.75], [0.5, None]],
    }


def test_run_batch_from_df_supports_var_kwargs_duplicate_index_and_ndarray_outputs(
    tmp_path: Path,
) -> None:
    df_a = pd.DataFrame({"f1": [1.0, -2.0], "f2": [0.5, -1.0]})
    df_b = pd.DataFrame({"f1": [2.0], "f2": [1.0]})
    # Concatenating without ignore_index creates duplicate index label 0.
    combined = pd.concat([df_a, df_b])
    original_cols = list(combined.columns)

    model = _KwargsTabularModel(feature_cols=["f1", "f2"])
    out_df, config = model.run_batch_from_df(combined)

    # Input DataFrame must not be mutated in place.
    assert list(combined.columns) == original_cols
    assert config["inputVariableNames"] == ["f1", "f2"]
    assert len(out_df) == 3

    # Duplicate index rows must keep distinct predictions rather than overwriting each other.
    row0_probs, row1_probs, row2_probs = out_df["output"].tolist()
    assert isinstance(row0_probs, list) and len(row0_probs) == 2
    assert row0_probs != row2_probs
    assert out_df["predicted_label"].tolist() == [1, 0, 1]

    model.write_output_to_directory(out_df, config, str(tmp_path), fmt="json")
    saved_records = json.loads((tmp_path / "dataset.json").read_text(encoding="utf-8"))
    assert len(saved_records) == 3
    assert [r["predicted_label"] for r in saved_records] == [1, 0, 1]


def test_run_batch_from_df_populates_steps_column_when_trace_is_present() -> None:
    df = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})
    model = _ExplicitParamModel()

    fake_trace = MagicMock()
    fake_trace.to_dict.return_value = [{"name": "predict", "inputs": {"x1": 1.0}}]

    with patch(
        "openlayer.lib.core.base_model.tracer.get_current_trace",
        return_value=fake_trace,
    ), patch(
        "openlayer.lib.core.base_model.tracer.post_process_trace",
        return_value=({"latency": 12.5, "tokens": 0}, None),
    ):
        out_df, config = model.run_batch_from_df(df)

    assert out_df["output"].tolist() == [4.0, 6.0]
    assert config["inputVariableNames"] == ["x1", "x2"]
    assert config["latencyColumnName"] == "latency"
    assert isinstance(out_df["steps"].iloc[0], list)


def test_metric_runner_and_base_metric_write_json_dataset_and_numpy_outputs(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "val_set"
    dataset_dir.mkdir()
    initial_df = pd.DataFrame({"label": [1, 0, 1], "predicted_label": [1, 0, 0]})
    data_path = dataset_dir / "dataset.json"
    initial_df.to_json(data_path, orient="records", indent=4)

    ds = Dataset(
        name="val_set",
        config={},
        df=initial_df.copy(),
        output_path=str(dataset_dir),
        data_format="json",
    )

    metric = _CustomNumpyMetric()
    metric.compute([ds])

    runner = MetricRunner()
    runner.datasets = [ds]
    runner._write_updated_datasets_to_output()

    metric_file = dataset_dir / "metrics" / "numpy_f1_metric.json"
    saved_metric = json.loads(metric_file.read_text(encoding="utf-8"))
    assert saved_metric["value"] == pytest.approx(2.0 / 3.0)
    assert saved_metric["meta"]["tp"] == 1
    assert saved_metric["meta"]["all_correct"] is False
    assert saved_metric["meta"]["confusion_matrix"] == [[1, 0], [1, 1]]
    assert saved_metric["meta"]["undefined_ratio"] is None
    assert saved_metric["added_cols"] == ["is_correct"]

    updated_rows = json.loads(data_path.read_text(encoding="utf-8"))
    assert [r["is_correct"] for r in updated_rows] == [True, True, False]


def test_sklearn_logistic_regression_and_metrics_end_to_end(tmp_path: Path) -> None:
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    sklearn_metrics = pytest.importorskip("sklearn.metrics")

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(40, 3))
    y_train = (x_train[:, 0] + 0.5 * x_train[:, 1] > 0).astype(int)

    clf = sklearn_linear.LogisticRegression().fit(x_train, y_train)
    feature_cols = ["feat_0", "feat_1", "feat_2"]

    class SklearnWrapper(OpenlayerModel):
        def run(self, **kwargs: Any) -> RunReturn:
            row_arr = np.array([[kwargs[c] for c in feature_cols]], dtype=np.float64)
            return RunReturn(
                output=clf.predict_proba(row_arr)[0],
                other_fields={"pred": clf.predict(row_arr)[0]},
            )

    class SklearnF1Metric(BaseMetric):
        def get_key(self) -> str:
            return "sklearn_f1"

        def compute_on_dataset(self, dataset: Dataset) -> MetricReturn:
            y_true = dataset.df["target"].to_numpy()
            y_pred = dataset.df["pred"].to_numpy()
            f1 = sklearn_metrics.f1_score(y_true, y_pred)
            cm = sklearn_metrics.confusion_matrix(y_true, y_pred)
            return MetricReturn(value=f1, meta={"confusion_matrix": cm})

    test_df = pd.DataFrame(x_train[:6], columns=feature_cols)
    test_df["target"] = y_train[:6]

    out_df, config = SklearnWrapper().run_batch_from_df(test_df)
    out_dir = tmp_path / "sklearn_out"
    SklearnWrapper().write_output_to_directory(out_df, config, str(out_dir), fmt="json")

    ds = Dataset(
        name="sklearn_test",
        config=config,
        df=out_df,
        output_path=str(out_dir),
        data_format="json",
    )
    SklearnF1Metric().compute([ds])

    saved = json.loads((out_dir / "metrics" / "sklearn_f1.json").read_text(encoding="utf-8"))
    assert 0.0 <= saved["value"] <= 1.0
    assert isinstance(saved["meta"]["confusion_matrix"], list)
