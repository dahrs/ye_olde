"""Unit tests for ye_olde.ingest.splits."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ye_olde.ingest import splits
from ye_olde.ingest.splits import SplitConfig


def _config(**overrides: object) -> SplitConfig:
    data: dict[str, object] = {
        "bible_books": {"test": ["JOH"], "dev": ["PHI"]},
        "works": {"test": ["grc-165-Electrum-Lucian-Perseus_Digital_Library"], "dev": []},
        "test_percent": 0,
        "dev_percent": 0,
        "perseus_bible_books": {"John": "JOH", "Titus": "TIT"},
    }
    data.update(overrides)
    return SplitConfig.model_validate(data)


def test_record_split_puts_bible_pairs_by_book_whatever_the_edition() -> None:
    config = _config()
    for pair_id in ("bible_latVUCxeng-kjv_JOH_1_1", "bible_eng-kjvxengwebp_JOH_3_16"):
        assert splits.record_split({"pair_id": pair_id, "citation": "JOH 1:1"}, "any-work", config) == "test"
    assert splits.record_split({"pair_id": "bible_x_PHI_1_1", "citation": "PHI 1:1"}, "w", config) == "dev"
    assert splits.record_split({"pair_id": "bible_x_MAT_1_1", "citation": "MAT 1:1"}, "w", config) == "train"


def test_work_split_uses_listed_works_first() -> None:
    assert splits.work_split("grc-165-Electrum-Lucian-Perseus_Digital_Library", _config()) == "test"


def test_work_split_sends_perseus_new_testament_books_with_their_bible_book() -> None:
    config = _config()
    assert splits.work_split("grc-90-John-New_Testament-Perseus_Digital_Library", config) == "test"
    assert splits.work_split("grc-65-Titus-New_Testament-Perseus_Digital_Library", config) == "train"


def test_work_split_rejects_unmapped_new_testament_book() -> None:
    with pytest.raises(ValueError, match="perseus_bible_books"):
        splits.work_split("grc-95-Unknown-New_Testament-Perseus_Digital_Library", _config())


def test_work_split_hash_rule_is_stable_and_respects_percentages() -> None:
    keys = [f"grc-{i}-Work_{i}-Someone-Perseus_Digital_Library" for i in range(400)]
    everything_test = _config(test_percent=100)
    assert {splits.work_split(k, everything_test) for k in keys} == {"test"}
    config = _config(test_percent=10, dev_percent=10)
    first = [splits.work_split(k, config) for k in keys]
    assert first == [splits.work_split(k, config) for k in keys]
    assert 0.05 < first.count("test") / len(keys) < 0.15
    assert 0.05 < first.count("dev") / len(keys) < 0.15


def test_split_config_rejects_a_book_in_both_held_out_splits() -> None:
    with pytest.raises(ValidationError, match="both test and dev"):
        _config(bible_books={"test": ["JOH"], "dev": ["JOH"]})


def test_split_config_rejects_percentages_over_100() -> None:
    with pytest.raises(ValidationError, match="sum to at most 100"):
        _config(test_percent=60, dev_percent=50)


def test_load_split_config_reads_the_real_catalog() -> None:
    config = splits.load_split_config(Path(__file__).resolve().parents[2] / "data/catalog/eval_split.yaml")
    assert "JOH" in config.bible_books["test"]
    assert config.perseus_bible_books["Titus"] == "TIT"
