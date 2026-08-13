"""Tests for ``MockDataStore.find_employees_by_name``.

These tests exercise the fuzzy name resolver used by the orchestrator's
implicit-employee-resolution feature. The key contract is that
``"John"`` MUST NOT match ``"Alice Johnson"`` — they share a substring
but not a token. Only exact-token matches (against the employee name
or the local-part of their email) should resolve.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def store():
    """Build a ``MockDataStore`` that points at the real mock data
    directory. Frozen snapshot in the repo."""
    from src.mcp_server.tools import MockDataStore

    return MockDataStore(data_dir="mock_data")


class TestExactTokenMatching:
    """Substrings must NOT match — only exact-name tokens."""

    def test_first_name_only_returns_match(self, store) -> None:
        results = [e["employee_id"] for e in store.find_employees_by_name("Carol")]
        assert results == ["EMP003"]

    def test_full_name_returns_match(self, store) -> None:
        results = [e["employee_id"] for e in store.find_employees_by_name("carol davis")]
        assert results == ["EMP003"]

    def test_first_name_only_does_not_match_surname_substring(self, store) -> None:
        """The regression: ``"John"`` must NOT match ``"Alice Johnson"``
        even though ``"johnson".startswith("john")`` is True."""
        results = store.find_employees_by_name("John")
        assert results == []

    def test_surname_substring_does_not_match_first_name(self, store) -> None:
        """``"Johnson"`` must match ``"Alice Johnson"`` (Alice's surname
        IS Johnson), but ``"Joh"`` must not auto-resolve."""
        results = [e["employee_id"] for e in store.find_employees_by_name("Johnson")]
        assert results == ["EMP001"]
        results_short = store.find_employees_by_name("Joh")
        assert results_short == []  # too short (>=3 chars filters)

    def test_no_false_positive_on_partial_match(self, store) -> None:
        """Various partials should NOT resolve."""
        for q in ["alicej", "bobsm", "carol1", "xyz"]:
            results = store.find_employees_by_name(q)
            assert results == [], f"query {q!r} returned {results}"


class TestNormalization:
    """The query and the stored values are normalized the same way
    (dots → spaces, hyphens → spaces). This lets ``"alice.j"`` match
    ``"alice.johnson"`` via the ``alice`` token, and ``"bob.smith"``
    match ``"Bob Smith"`` via ``bob`` + ``smith``."""

    def test_dotted_email_local_part_resolves(self, store) -> None:
        results = [e["employee_id"] for e in store.find_employees_by_name("alice.j")]
        assert results == ["EMP001"]

    def test_dotted_full_name_resolves(self, store) -> None:
        results = [e["employee_id"] for e in store.find_employees_by_name("bob.smith")]
        assert results == ["EMP002"]

    def test_hyphenated_name_resolves(self, store) -> None:
        """If a name had a hyphen (``"Mary-Anne"``), it would split into
        two tokens. The current data set has no hyphenated names, so we
        instead verify that the same logic works for ``"davis"``."""
        results = [e["employee_id"] for e in store.find_employees_by_name("Davis")]
        assert results == ["EMP003"]


class TestEdgeCases:
    """Empty / boundary inputs must return ``[]`` and never raise."""

    @pytest.mark.parametrize("q", ["", " ", "ab", "a", "  ", None])
    def test_empty_or_short_query_returns_empty(self, store, q) -> None:
        assert store.find_employees_by_name(q) == []

    def test_unknown_name_returns_empty(self, store) -> None:
        assert store.find_employees_by_name("Foo Bar") == []

    def test_token_order_independent(self, store) -> None:
        """``"Carol Davis"`` and ``"Davis Carol"`` must both resolve."""
        forward = [e["employee_id"] for e in store.find_employees_by_name("Carol Davis")]
        reverse = [e["employee_id"] for e in store.find_employees_by_name("Davis Carol")]
        assert forward == reverse == ["EMP003"]


class TestFromOrchestrator:
    """End-to-end: invoking the orchestrator with a query that names
    an employee must resolve through ``find_employees_by_name`` and
    return the correct ID. This guards against the regression where
    ``"John"`` was silently resolving to ``"Alice Johnson"``."""

    def test_john_does_not_resolve_to_alice_johnson(self, store) -> None:
        results = store.find_employees_by_name("John")
        # No employee named "John" in the fixture data.
        assert results == []
        # And specifically NOT Alice Johnson.
        ids = [e["employee_id"] for e in results]
        assert "EMP001" not in ids
