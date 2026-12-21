from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa

from openlayer.lib.data import upload_batch_inferences
from openlayer.types.inference_pipelines.data_stream_params import ConfigTabularRegressionData


def test_csv_preserves_configured_inference_ids(tmp_path: Path) -> None:
    path = tmp_path / "batch.csv"
    path.write_text("code,units,prediction\n0012,1,1.5\n12,2,2.5\nNA,,3.5\n,4,4.5\n", encoding="utf-8")
    config = ConfigTabularRegressionData(
        inference_id_column_name="code", feature_names=["units"], predictions_column_name="prediction"
    )
    tables: list[pa.Table] = []

    def capture(file_path: str, **_kwargs: object) -> Mock:
        tables.append(pa.ipc.open_stream(file_path).read_all())
        return Mock(status_code=200)

    with patch("openlayer.lib.data._upload.Uploader") as uploader:
        uploader.return_value.upload.side_effect = capture
        upload_batch_inferences(Mock(), "test", config, dataset_path=str(path))

    assert tables[0]["code"].to_pylist() == ["0012", "12", "NA", None]
    assert tables[0]["units"].to_pylist() == [1, 2, None, 4]
    assert tables[0]["prediction"].to_pylist() == [1.5, 2.5, 3.5, 4.5]
