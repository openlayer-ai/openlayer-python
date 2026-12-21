"""Upload a batch of inferences to the Openlayer platform."""

import time
import logging
import tempfile
from typing import Optional

import httpx
import pandas as pd
import pyarrow as pa

from . import StorageType, _upload
from ... import Openlayer
from ..._utils import maybe_transform
from ...types.inference_pipelines import data_stream_params

log: logging.Logger = logging.getLogger(__name__)


def upload_batch_inferences(
    client: Openlayer,
    inference_pipeline_id: str,
    config: data_stream_params.Config,
    dataset_df: Optional[pd.DataFrame] = None,
    dataset_path: Optional[str] = None,
    storage_type: Optional[StorageType] = None,
    merge: bool = False,
) -> None:
    """Uploads a batch of inferences to the Openlayer platform."""
    if dataset_df is None and dataset_path is None:
        raise ValueError("Either dataset_df or dataset_path must be provided.")
    if dataset_df is not None and dataset_path is not None:
        raise ValueError("Only one of dataset_df or dataset_path should be provided.")

    uploader = _upload.Uploader(client, storage_type)
    object_name = f"batch_data_{time.time()}_{inference_pipeline_id}.arrow"

    # Fetch presigned url
    presigned_url_response = client.storage.presigned_url.create(
        object_name=object_name,
    )

    # Write dataset and config to temp directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Both inputs are uploaded as an Arrow IPC stream. The object key is already
        # committed to `.arrow` by the presigned URL above, and the backend dispatches
        # on that extension when it reads the batch back — so a CSV has to be
        # converted here rather than uploaded as-is.
        if dataset_df is None:
            id_column = config.get("inference_id_column_name")
            if id_column:
                # Keep IDs out of pandas' numeric and missing-value inference (e.g. "0012" and "NA").
                # Wrap only this column so other columns retain their normal CSV parsing.
                dataset_df = pd.read_csv(dataset_path, converters={id_column: lambda value: (value,)})
                if id_column in dataset_df:
                    dataset_df[id_column] = dataset_df[id_column].map(lambda cell: cell[0] or None)
            else:
                dataset_df = pd.read_csv(dataset_path)

        temp_file_path = f"{tmp_dir}/dataset.arrow"
        pa_table = pa.Table.from_pandas(dataset_df)
        pa_schema = pa_table.schema

        with pa.ipc.RecordBatchStreamWriter(temp_file_path, pa_schema) as writer:
            writer.write_table(pa_table, max_chunksize=16384)

        # camelCase the config
        config = maybe_transform(config, data_stream_params.Config)

        # Upload file to Openlayer storage
        log.info("Uploading file to Openlayer")
        response = uploader.upload(
            file_path=temp_file_path,
            object_name=object_name,
            presigned_url_response=presigned_url_response,
        )
        if response.status_code >= 300 or response.status_code < 200:
            raise ValueError(f"Failed to upload file to storage: {response.text}")

    # Notify the backend
    client.post(
        f"/inference-pipelines/{inference_pipeline_id}/data",
        cast_to=httpx.Response,
        body={
            "storageUri": presigned_url_response.storage_uri,
            "performDataMerge": merge,
            "config": config,
        },
    )
    log.info("Success! Uploaded batch inferences")


def update_batch_inferences(
    client: Openlayer,
    inference_pipeline_id: str,
    dataset_df: pd.DataFrame,
    config: data_stream_params.Config,
    storage_type: Optional[StorageType] = None,
) -> None:
    """Updates a batch of inferences on the Openlayer platform."""
    if config["inference_id_column_name"] is None:
        raise ValueError("inference_id_column_name must be set in config")
    upload_batch_inferences(
        client=client,
        inference_pipeline_id=inference_pipeline_id,
        dataset_df=dataset_df,
        config=config,
        storage_type=storage_type,
        merge=True,
    )
