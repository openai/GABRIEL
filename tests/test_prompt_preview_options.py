import asyncio

import pandas as pd
import pytest

import gabriel


@pytest.mark.parametrize("task", ["classify", "codify"])
@pytest.mark.parametrize("preview", [None, False, True], ids=["default", "disabled", "enabled"])
def test_print_example_prompt_reaches_dispatch(monkeypatch, tmp_path, task, preview):
    calls = []

    async def classify_responses(*, identifiers, print_example_prompt, **kwargs):
        calls.append(("classify", print_example_prompt))
        return pd.DataFrame({"Identifier": identifiers, "Response": ['{"cat": true}']})

    async def codify_responses(*, identifiers, print_example_prompt, **kwargs):
        calls.append(("codify", print_example_prompt))
        return pd.DataFrame({"Identifier": identifiers, "Response": ["{}"]})

    monkeypatch.setattr("gabriel.tasks.classify.get_all_responses", classify_responses)
    monkeypatch.setattr("gabriel.tasks.codify.get_all_responses", codify_responses)

    options = {} if preview is None else {"print_example_prompt": preview}
    data = pd.DataFrame({"text": ["A short sample."]})
    if task == "classify":
        result = asyncio.run(
            gabriel.classify(
                data, "text", labels={"cat": "Test label"}, save_dir=str(tmp_path), **options
            )
        )
        assert result["cat"].tolist() == [True]
        expected_tasks = ["classify"]
    else:
        result = asyncio.run(
            gabriel.codify(
                data,
                "text",
                categories={"cat": "Test category"},
                save_dir=str(tmp_path),
                n_rounds=2,
                **options,
            )
        )
        assert result["cat"].tolist() == [[]]
        expected_tasks = ["codify", "classify", "codify"]

    assert calls == [(stage, preview is not False) for stage in expected_tasks]
