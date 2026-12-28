import asyncio

import pytest

from gabriel.utils import get_all_responses


@pytest.mark.parametrize(
    ("prompts", "identifiers"),
    [(["one", "two"], ["a"]), (["one"], ["a", "b"])],
)
def test_mismatched_identifiers_preserve_checkpoint(tmp_path, prompts, identifiers):
    checkpoint = tmp_path / "responses.csv"
    batch_state = tmp_path / "responses.csv.batch_state.json"
    original = {
        checkpoint: b'Identifier,Response,Successful\na,cached,True\n',
        batch_state: b'{"batches": []}\n',
    }
    for path, contents in original.items():
        path.write_bytes(contents)

    async def respond(prompt, **kwargs):
        raise AssertionError("A mismatched request must not reach dispatch.")

    with pytest.raises(ValueError, match="prompts and identifiers must have the same length"):
        asyncio.run(
            get_all_responses(
                prompts,
                identifiers,
                save_path=str(checkpoint),
                reset_files=True,
                use_dummy=True,
                response_fn=respond,
                verbose=False,
            )
        )

    assert {path: path.read_bytes() for path in original} == original
