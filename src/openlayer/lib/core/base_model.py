"""Base class for an Openlayer model."""

import os
import abc
import json
import time
import inspect
import argparse
from typing import Any, Dict, Tuple
from dataclasses import field, dataclass

import pandas as pd

from ..tracing import tracer
from ..utils import json_serialize


@dataclass
class RunReturn:
    """The return type of the `run` method in the Openlayer model."""

    output: Any
    """The output of the model."""

    other_fields: Dict[str, Any] = field(default_factory=dict)
    """Any other fields that you want to log."""


class OpenlayerModel(abc.ABC):
    """Interface for the Openlayer model.

    Your model's class should inherit from this class and implement either:
    -  the `run` method (which takes a single row of data as input and returns
    a `RunReturn` object)
    - `run_batch_from_df` method (which takes a pandas DataFrame as input and returns
    a tuple of a DataFrame and a config dict).

    It is more conventional to implement the `run` method.

    Refer to Openlayer's templates for examples of how to implement this class.
    """

    custom_args: dict = {}

    def run_from_cli(self) -> None:
        """Run the model from the command line."""
        parser = argparse.ArgumentParser(description="Run data through a model.")
        parser.add_argument("--dataset-path", type=str, required=True, help="Path to the dataset")
        parser.add_argument(
            "--output-dir",
            type=str,
            required=False,
            help="Directory to dump the results in",
        )
        parser.add_argument(
            "--custom-args",
            type=str,
            required=False,
            help="Custom arguments in format 'key1=value1,key2=value2'",
        )

        # Parse the arguments
        args = parser.parse_args()

        # Parse custom arguments string
        custom_args = {}
        if args.custom_args:
            pairs = args.custom_args.split(",")
            for pair in pairs:
                if "=" in pair:
                    key, value = pair.split("=", 1)
                    custom_args[key] = value
        self.custom_args = custom_args

        return self.batch(
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
        )

    def batch(self, dataset_path: str, output_dir: str) -> None:
        """Reads the dataset from a file and runs the model on it."""
        # Load the dataset into a pandas DataFrame
        fmt = "csv"
        if dataset_path.endswith(".csv"):
            df = pd.read_csv(dataset_path)
        elif dataset_path.endswith(".json"):
            df = pd.read_json(dataset_path, orient="records")
            fmt = "json"
        else:
            raise ValueError(f"Unsupported dataset format: {dataset_path}")

        # Call the model's run_batch method, passing in the DataFrame
        output_df, config = self.run_batch_from_df(df)
        self.write_output_to_directory(output_df, config, output_dir, fmt)

    def run_batch_from_df(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """Function that runs the model and returns the result."""
        input_columns = list(df.columns)
        df = df.copy()

        # Get the signature of the 'run' method
        run_signature = inspect.signature(self.run)
        accepts_var_keyword = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in run_signature.parameters.values()
        )
        explicit_params = [
            name
            for name, param in run_signature.parameters.items()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]

        n_rows = len(df)
        outputs: list = [None] * n_rows
        extra_columns: Dict[str, list] = {}
        trace_columns: Dict[str, list] = {}

        for pos, (_, row) in enumerate(df.iterrows()):
            row_dict = row.to_dict()
            if accepts_var_keyword:
                filtered_kwargs = row_dict
            else:
                filtered_kwargs = {k: v for k, v in row_dict.items() if k in explicit_params}

            output = self.run(**filtered_kwargs)
            outputs[pos] = json_serialize(output.output)

            for k, v in output.other_fields.items():
                if k not in extra_columns:
                    extra_columns[k] = [df.iloc[i][k] if k in df.columns else None for i in range(n_rows)]
                extra_columns[k][pos] = json_serialize(v)

            trace = tracer.get_current_trace()
            if trace:
                processed_trace, _ = tracer.post_process_trace(trace_obj=trace)
                trace_updates = {"steps": json_serialize(trace.to_dict())}
                for trace_key in ("latency", "cost", "tokens", "context"):
                    if trace_key in processed_trace:
                        trace_updates[trace_key] = processed_trace[trace_key]
                for trace_key, trace_val in trace_updates.items():
                    if trace_key not in trace_columns:
                        trace_columns[trace_key] = [
                            df.iloc[i][trace_key] if trace_key in df.columns else None for i in range(n_rows)
                        ]
                    trace_columns[trace_key][pos] = trace_val

        def _to_series(col_values: list) -> pd.Series:
            has_nested = any(isinstance(v, (list, dict, tuple)) for v in col_values)
            return pd.Series(
                col_values,
                index=df.index,
                dtype=object if has_nested else None,
            )

        df["output"] = _to_series(outputs)
        for col_name, col_values in extra_columns.items():
            df[col_name] = _to_series(col_values)
        for col_name, col_values in trace_columns.items():
            df[col_name] = _to_series(col_values)

        if accepts_var_keyword:
            input_var_names = list(
                dict.fromkeys(explicit_params + [c for c in input_columns if c not in explicit_params])
            )
        else:
            input_var_names = explicit_params

        config: Dict[str, Any] = {
            "outputColumnName": "output",
            "inputVariableNames": input_var_names,
            "metadata": {
                "output_timestamp": time.time(),
            },
        }

        if "latency" in df.columns:
            config["latencyColumnName"] = "latency"
        if "cost" in df.columns:
            config["costColumnName"] = "cost"
        if "tokens" in df.columns:
            config["numOfTokenColumnName"] = "tokens"
        if "context" in df.columns:
            config["contextColumnName"] = "context"

        for k, v in self.custom_args.items():
            config["metadata"][k] = v

        return df, config

    def write_output_to_directory(
        self,
        output_df: pd.DataFrame,
        config: Dict[str, Any],
        output_dir: str,
        fmt: str = "json",
    ):
        """Writes the output DataFrame to a file in the specified directory based on the
        given format.
        """
        # Create the directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Determine the filename based on the dataset name and format
        filename = f"dataset.{fmt}"
        output_path = os.path.join(output_dir, filename)

        # Write the config to a json file
        config_path = os.path.join(output_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(json_serialize(config), f, indent=4, allow_nan=False)

        # Write the DataFrame to the file based on the specified format
        if fmt == "csv":
            output_df.to_csv(output_path, index=False)
        elif fmt == "json":
            output_df.to_json(output_path, orient="records", indent=4)
        else:
            raise ValueError("Unsupported format. Please choose 'csv' or 'json'.")

        print(f"Output written to {output_path}")  # noqa: T201

    @abc.abstractmethod
    def run(self, **kwargs) -> RunReturn:
        """Function that runs the model and returns the result."""
        pass
