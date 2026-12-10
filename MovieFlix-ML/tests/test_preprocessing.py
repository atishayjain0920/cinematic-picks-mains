"""Tests for MovieFlix preprocessing utilities."""

import pandas as pd

from utils.preprocessing import normalize_column_names, normalize_text, parse_directors, parse_name_list


def test_normalize_column_names_uses_snake_case() -> None:
    """Column names should be predictable for downstream merge code."""
    frame = pd.DataFrame({"Movie ID": [1], "Vote-Average": [8.5]})

    normalized = normalize_column_names(frame)

    assert list(normalized.columns) == ["movie_id", "vote_average"]


def test_parse_name_list_extracts_names_from_tmdb_records() -> None:
    """TMDB list-like string fields should become clean text tokens."""
    value = "[{'id': 1, 'name': 'Science Fiction'}, {'id': 2, 'name': 'Time Travel'}]"

    assert parse_name_list(value) == ["science fiction", "time travel"]


def test_parse_directors_extracts_directing_crew_only() -> None:
    """Only crew members with Director jobs should be included as directors."""
    value = "[{'job': 'Director', 'name': 'Christopher Nolan'}, {'job': 'Producer', 'name': 'Emma Thomas'}]"

    assert parse_directors(value) == ["christopher nolan"]


def test_normalize_text_compacts_whitespace_and_separators() -> None:
    """Content text should be lowercase and compact for vectorization."""
    assert normalize_text("Sci-Fi | Action, Adventure") == "sci fi action adventure"
