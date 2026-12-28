import asyncio

import pandas as pd
import pytest

import gabriel


@pytest.mark.parametrize(
    ("task", "attribute_option"),
    [("rate", "attributes"), ("classify", "labels"), ("extract", "attributes")],
)
@pytest.mark.parametrize("batch_size", [0, 1.5])
def test_invalid_attribute_batch_size_preserves_checkpoint(
    tmp_path, task, attribute_option, batch_size
):
    original = {
        "attributes.json": b'{"saved": "old definition"}\n',
        "fixture_attrs.json": b'{"saved": "old definition"}\n',
        "fixture_run_metadata.json": b'{"attribute_batches": [["saved"]]}\n',
        "fixture_raw_responses.csv": b"Identifier,Response\n001,cached\n",
    }
    for name, contents in original.items():
        (tmp_path / name).write_bytes(contents)

    with pytest.raises(ValueError, match="n_attributes_per_run must be None or an integer >= 1"):
        asyncio.run(
            getattr(gabriel, task)(
                pd.DataFrame({"text": ["sample"]}),
                "text",
                file_name="fixture.csv",
                save_dir=str(tmp_path),
                n_attributes_per_run=batch_size,
                reset_files=True,
                use_dummy=True,
                **{attribute_option: {"new": "new definition"}},
            )
        )

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original
