"""Unit tests for ye_olde.ingest.training_data."""

from __future__ import annotations

from ye_olde.ingest import training_data as td


def test_model_input_names_both_languages_and_years() -> None:
    assert (
        td.model_input("Arma virumque cano", "lat", -19, "eng", 1910)
        == "translate lat -19 to eng 1910: Arma virumque cano"
    )


def test_training_example_from_a_split_row() -> None:
    row = {
        "source_text": "λόγος",
        "source_lang": "grc",
        "source_year": 80,
        "target_lang": "eng",
        "target_year": 1769,
        "target_text": "Word",
    }
    assert td.training_example(row) == {"input": "translate grc 80 to eng 1769: λόγος", "target": "Word"}


def test_eval_item_adds_the_model_input_to_an_output_row() -> None:
    row = {
        "id": "x",
        "source": "λόγος",
        "source_lang": "grc",
        "source_year": 80,
        "target_lang": "eng",
        "target_year": 1901,
    }
    assert td.eval_item(row)["input"] == "translate grc 80 to eng 1901: λόγος"
    assert td.eval_item(row)["id"] == "x"
