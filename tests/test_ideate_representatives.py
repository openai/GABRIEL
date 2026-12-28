import asyncio

import pandas as pd
import pytest

from gabriel.tasks._run_utils import hash_identifier
from gabriel.tasks.ideate import Ideate, IdeateConfig


@pytest.mark.parametrize("deduplicate", [True, False])
def test_ideate_scores_one_row_per_representative(monkeypatch, tmp_path, deduplicate):
    alias = "Short variant."
    representative = "Full representative report."
    other = "Distinct report."
    reports = [alias, representative, representative, other]
    all_ids = [f"idea-{index:05d}" for index in range(len(reports))]
    expected_ids = [all_ids[1], all_ids[3]] if deduplicate else all_ids
    dedup_batches = []
    scored_ids = []

    async def generate(*, identifiers, **kwargs):
        return pd.DataFrame({"Identifier": identifiers, "Response": reports})

    async def group(*, identifiers, **kwargs):
        dedup_batches.extend(identifiers)
        return pd.DataFrame(
            {
                "Identifier": identifiers,
                "Response": [{hash_identifier(representative): [hash_identifier(alias)]}],
            }
        )

    async def score(self, frame, *args, **kwargs):
        scored_ids.extend(frame["idea_id"])
        return frame

    monkeypatch.setattr("gabriel.tasks.ideate.get_all_responses", generate)
    monkeypatch.setattr("gabriel.tasks.deduplicate.get_all_responses", group)
    monkeypatch.setattr(Ideate, "_apply_rate", score)

    task = Ideate(
        IdeateConfig(
            save_dir=str(tmp_path),
            n_ideas=len(reports),
            attributes={"quality": "Quality"},
            evaluation_mode="rate",
            use_seed_entities=False,
            deduplicate_ideas=deduplicate,
        )
    )
    result = asyncio.run(task.run("Fictional ideas", deduplicate_config_updates={"use_embeddings": False}))

    assert len(dedup_batches) == int(deduplicate)
    assert scored_ids == expected_ids
    assert result["idea_id"].tolist() == expected_ids
    assert pd.read_csv(tmp_path / "ideation_final.csv")["idea_id"].tolist() == expected_ids
