import asyncio
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from gabriel.utils import openai_utils as api


def test_batch_responses_and_error_file(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")

    async def upload(file, purpose):
        assert purpose == "batch"
        sent.extend(json.loads(line) for line in file[1])
        return SimpleNamespace(id="input")

    async def create(**kwargs):
        assert kwargs["endpoint"] == "/v1/responses"
        return SimpleNamespace(id="job")

    async def retrieve(bid):
        return SimpleNamespace(status="completed", output_file_id="ok", error_file_id="errors")

    async def content(file_id):
        if file_id == "errors":
            return json.dumps({"custom_id": "b", "response": None, "error": {"message": "failed"}})
        body = {
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "content": [{"type": "output_text", "text": "answer"}]},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20,
                      "output_tokens_details": {"reasoning_tokens": 14}},
        }
        return json.dumps({"custom_id": "a", "response": {"status_code": 200, "body": body}})

    client = SimpleNamespace(
        files=SimpleNamespace(create=upload, content=content),
        batches=SimpleNamespace(create=create, retrieve=retrieve),
    )
    monkeypatch.setattr(api, "_get_client", lambda *a, **kw: client)
    monkeypatch.setattr(api, "_get_rate_limit_headers", lambda *a, **kw: {})
    result = asyncio.run(api.get_all_responses(
        ["first", "second"], identifiers=["a", "b"], model="gpt-6-luna",
        reasoning_effort="low", use_batch=True, batch_wait_for_completion=True,
        save_path=str(tmp_path / "batch.csv"),
    )).set_index("Identifier")
    assert [item["custom_id"] for item in sent] == ["a", "b"]
    assert sent[0]["body"]["reasoning"] == {"effort": "low"}
    assert "temperature" not in sent[0]["body"]
    assert result.at["a", "Response"] == ["answer"]
    assert result.at["a", "Successful"]
    assert result.at["a", "Cost"] == pytest.approx(10 / 1e6)
    assert not result.at["b", "Successful"]


def test_retry_legacy_checkpoint_preserves_ids_and_column_order(tmp_path):
    path = tmp_path / "old.csv"
    pd.DataFrame([
        {"Identifier": "001", "Response": "kept", "Successful": True, "Output Tokens": 5},
        {"Identifier": "002", "Response": "", "Successful": False, "Output Tokens": 0},
    ]).to_csv(path, index=False)
    kwargs = dict(prompts=["one", "two"], identifiers=["001", "002"],
                  save_path=str(path), use_dummy=True, skip_tail_fails=False)
    for _ in range(2):
        result = asyncio.run(api.get_all_responses(**kwargs)).set_index("Identifier")
        assert len(result) == 2 and result["Successful"].all()
        assert result.at["001", "Output Tokens"] == 5
        assert result.at["002", "Output Tokens"] > 0
    assert len(pd.read_csv(path)) == 3  # append-only retry, then reuse


def test_custom_usage_cannot_break_successful_response():
    assert api._usage_cost({"input_tokens": "10", "output_tokens": "5"}, "gpt-6-luna") == pytest.approx(3.5e-6)
    assert api._usage_cost({"input_tokens": "unknown"}, "gpt-6-luna") is None


def test_audio_usage_separates_modalities():
    usage = {"prompt_tokens": 110, "completion_tokens": 3,
             "prompt_tokens_details": {"audio_tokens": 100}}
    assert api._usage_cost(usage, "gpt-audio-1.5") == pytest.approx((10 * 2.5 + 100 * 32 + 3 * 10) / 1e6)


def test_model_change_warns_and_keeps_history_until_reset(tmp_path):
    from gabriel.tasks._run_utils import load_run_metadata, update_run_metadata

    args = (str(tmp_path), "ratings")
    update_run_metadata(*args, model="gpt-5.6-luna")
    for _ in range(2):
        with pytest.warns(UserWarning, match="Model mismatch"):
            update_run_metadata(*args, model="gpt-6-luna")
    meta = load_run_metadata(*args, reset_files=False)
    assert meta["requested_models"] == ["gpt-5.6-luna", "gpt-6-luna"]
    assert meta["model"] == "gpt-6-luna"
    load_run_metadata(*args, reset_files=True)
    update_run_metadata(*args, model="gpt-6-luna")
    assert "requested_models" not in load_run_metadata(*args, reset_files=False)
