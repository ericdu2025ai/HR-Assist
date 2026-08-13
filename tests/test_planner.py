"""Unit tests for ``src.agent.planner.TaskPlanner``.

These tests exercise the planner's pure / easily-mocked surface:

* keyword-driven ``should_use_rag_only`` heuristic
* keyword-driven ``get_required_tools`` prediction
* ``build_user_prompt`` assembly for the synthesizer call

The planner instantiates an OpenAI client in its constructor; we swap
it out with the ``FakeOpenAIClient`` from ``conftest.py`` so no real
network call is made. None of these tests need that client for the
behaviour under test, but we keep the patch in place to mirror how the
orchestrator wires the planner in.
"""

from __future__ import annotations

import pytest

from src.agent.planner import TaskPlanner

from tests.conftest import FakeOpenAIClient


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #

def _make_planner() -> TaskPlanner:
    """Construct a planner whose OpenAI client never makes a call."""
    planner = TaskPlanner.__new__(TaskPlanner)
    planner.client = FakeOpenAIClient()
    planner.model = "gpt-4o-mini"
    return planner


# --------------------------------------------------------------------- #
# should_use_rag_only                                                    #
# --------------------------------------------------------------------- #

class TestShouldUseRagOnly:
    """The planner's cheap routing heuristic for ``tool_choice``."""

    @pytest.mark.parametrize(
        "query",
        [
            "What is the company's PTO policy?",
            "How does the remote work policy work?",
            "What are the rules for WFH?",
            "年假政策是什么?",
            "公司有什么福利?",
        ],
    )
    def test_pure_policy_questions_return_true(self, query: str) -> None:
        """No personal pronouns / no compliance phrasing → RAG-only is safe."""
        planner = _make_planner()
        assert planner.should_use_rag_only(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "How many PTO days do I have?",
            "Can I work from home?",
            "Am I eligible for remote work?",
            "我的年假还有多少天?",
            "我能不能在家办公?",
            "我是否符合远程办公条件?",
        ],
    )
    def test_personal_or_compliance_questions_return_false(self, query: str) -> None:
        """Personal pronouns / compliance phrasing forces MCP tool use."""
        planner = _make_planner()
        assert planner.should_use_rag_only(query) is False

    def test_empty_query_returns_true(self) -> None:
        """Empty query has no personal signals → safe to treat as RAG-only."""
        planner = _make_planner()
        assert planner.should_use_rag_only("") is True

    def test_employee_id_present_disables_rag_only(self) -> None:
        """With an employee_id supplied, the LLM is allowed to call identity
        tools. We err on the side of enabling tools rather than forcing RAG
        — a false-positive tool round-trip is cheap, and a false negative
        (refusing to call check_pto_balance for "PTO days left for EMP003")
        is exactly the bug we're guarding against."""
        planner = _make_planner()
        assert (
            planner.should_use_rag_only("general policy question", employee_id="EMP001")
            is False
        )


# --------------------------------------------------------------------- #
# get_required_tools                                                     #
# --------------------------------------------------------------------- #

class TestGetRequiredTools:
    """Keyword-based prediction used by the orchestrator's tool guard."""

    def test_pto_query(self) -> None:
        planner = _make_planner()
        tools = planner.get_required_tools("How many vacation days do I have?")
        assert "check_pto_balance" in tools

    def test_benefits_query(self) -> None:
        planner = _make_planner()
        tools = planner.get_required_tools("What medical insurance do I have?")
        assert "lookup_benefits_status" in tools

    def test_remote_work_query(self) -> None:
        planner = _make_planner()
        tools = planner.get_required_tools("Am I allowed to work remotely?")
        assert "lookup_employee_profile" in tools
        assert "check_policy_compliance" in tools

    def test_profile_query(self) -> None:
        planner = _make_planner()
        tools = planner.get_required_tools("Who is my manager?")
        assert "lookup_employee_profile" in tools

    def test_general_policy_query_predicts_search(self) -> None:
        planner = _make_planner()
        tools = planner.get_required_tools("What is the policy on parental leave?")
        assert "search_policy_documents" in tools

    def test_create_ticket_query(self) -> None:
        planner = _make_planner()
        # The keyword list uses literal substrings ("open ticket" not
        # "open a ticket") and PROFILE keywords include "me" / "my", so
        # the guard is biased toward false positives. We assert the
        # targeted tool is present regardless of extra matches.
        tools = planner.get_required_tools("Please open ticket for employee EMP001")
        assert "create_mock_hr_ticket" in tools

    def test_draft_email_query(self) -> None:
        planner = _make_planner()
        # The planner's keyword list uses literal substrings like "draft email"
        # and "email hr"; the guard is biased toward false positives, so we
        # only assert the targeted tool is present.
        tools = planner.get_required_tools("Please draft email to HR")
        assert "draft_hr_email" in tools

    def test_empty_query_returns_empty(self) -> None:
        planner = _make_planner()
        assert planner.get_required_tools("") == []

    def test_unrelated_query_returns_empty_or_minimal(self) -> None:
        """A gibberish query should not pull in random tools."""
        planner = _make_planner()
        tools = planner.get_required_tools("foo bar baz qux")
        # No keywords hit → no tool predictions.
        assert tools == []

    def test_no_duplicate_entries(self) -> None:
        """The planner must dedupe tools even when multiple keywords match."""
        planner = _make_planner()
        tools = planner.get_required_tools("my pto vacation time off leave")
        assert len(tools) == len(set(tools))


# --------------------------------------------------------------------- #
# build_user_prompt                                                      #
# --------------------------------------------------------------------- #

class TestBuildUserPrompt:
    """Assemble the synthesizer prompt from tool results + RAG + employee."""

    def _chunks(self):
        return [
            {
                "document_id": "pto-policy",
                "title": "Paid Time Off (PTO) Policy",
                "heading": "Annual Entitlement",
                "content": "Full-time employees accrue 15 days of PTO per year.",
                "metadata": {"source": "policies/pto-policy.md"},
            },
            {
                "document_id": "remote-work-policy",
                "title": "Remote Work Policy",
                "heading": "Eligibility",
                "content": "Remote eligibility depends on role and tenure.",
                "metadata": {"source": "policies/remote-work-policy.md"},
            },
        ]

    def test_includes_tool_results(self) -> None:
        planner = _make_planner()
        tool_results = [
            {
                "tool": "check_pto_balance",
                "arguments": {"employee_id": "EMP001"},
                "result": {"success": True, "available_days": 8},
            }
        ]
        prompt = planner.build_user_prompt(
            query="How many PTO days do I have?",
            tool_results=tool_results,
            retrieved_chunks=[],
            employee_context={},
        )
        assert "MCP Tool: check_pto_balance" in prompt
        assert "available_days" in prompt
        assert "Question: How many PTO days do I have?" in prompt

    def test_skips_failed_tool_results(self) -> None:
        planner = _make_planner()
        tool_results = [
            {
                "tool": "check_pto_balance",
                "arguments": {"employee_id": "EMP001"},
                "result": {"success": False, "error": "not found"},
            }
        ]
        prompt = planner.build_user_prompt(
            query="q",
            tool_results=tool_results,
            retrieved_chunks=[],
            employee_context={},
        )
        # Failed tool results are filtered out by the planner.
        assert "MCP Tool: check_pto_balance" not in prompt

    def test_includes_employee_context(self) -> None:
        planner = _make_planner()
        prompt = planner.build_user_prompt(
            query="q",
            tool_results=[],
            retrieved_chunks=[],
            employee_context={"name": "Alice", "department": "Engineering"},
        )
        assert "Employee Information:" in prompt
        assert "Alice" in prompt
        assert "Engineering" in prompt

    def test_includes_policy_chunks_with_source_markers(self) -> None:
        planner = _make_planner()
        prompt = planner.build_user_prompt(
            query="q",
            tool_results=[],
            retrieved_chunks=self._chunks(),
            employee_context={},
        )
        assert "Policy Documents (from RAG):" in prompt
        assert "[Source 1:" in prompt
        assert "[Source 2:" in prompt
        assert "Annual Entitlement" in prompt

    def test_handles_missing_optional_inputs(self) -> None:
        planner = _make_planner()
        prompt = planner.build_user_prompt(
            query="q",
            tool_results=[],
            retrieved_chunks=[],
            employee_context={},
        )
        assert "Question: q" in prompt
        assert "Policy Documents" not in prompt
        assert "Employee Information" not in prompt

    def test_tool_results_without_success_key_are_skipped(self) -> None:
        """A tool result missing ``success`` must not break the prompt build."""
        planner = _make_planner()
        tool_results = [
            {
                "tool": "check_policy_compliance",
                "arguments": {},
                "result": {"compliant": True},  # no success key
            }
        ]
        # Should not raise; missing success means we treat it as not-successful.
        prompt = planner.build_user_prompt(
            query="q",
            tool_results=tool_results,
            retrieved_chunks=[],
            employee_context={},
        )
        assert "MCP Tool: check_policy_compliance" not in prompt


# --------------------------------------------------------------------- #
# System prompts                                                         #
# --------------------------------------------------------------------- #

class TestSystemPrompts:
    """Sanity-check the two system prompts stay non-empty and informative."""

    def test_main_system_prompt_mentions_tools(self) -> None:
        assert "MCP" in TaskPlanner.SYSTEM_PROMPT
        # All advertised tools should be referenced.
        for tool in [
            "lookup_employee_profile",
            "check_pto_balance",
            "lookup_benefits_status",
            "search_policy_documents",
        ]:
            assert tool in TaskPlanner.SYSTEM_PROMPT

    def test_rag_only_system_prompt_isolates_rag(self) -> None:
        assert "RAG" in TaskPlanner.RAG_ONLY_SYSTEM_PROMPT
        assert "Do NOT call any tools" in TaskPlanner.RAG_ONLY_SYSTEM_PROMPT

    def test_main_system_prompt_handles_self_identified_employee_id(self) -> None:
        """When employee_id is missing, the LLM is told to lift the ID from
        the user's own message (e.g. 'I'm EMP004', '我是 EMP004') instead of
        asking again or guessing."""
        prompt = TaskPlanner.SYSTEM_PROMPT
        assert "When employee_id is missing or null" in prompt
        assert "I'm EMP004" in prompt
        assert "我是 EMP004" in prompt
        assert "Do NOT" in prompt  # covers both don't-ask and don't-guess rules
        assert "invent or guess" in prompt

    def test_main_system_prompt_tells_llm_to_ask_when_id_truly_missing(self) -> None:
        """When no employee_id is provided AND the message does not mention
        one, the LLM must ask the user which employee they mean rather than
        fabricating a lookup."""
        prompt = TaskPlanner.SYSTEM_PROMPT
        assert "does NOT contain an employee ID" in prompt
        assert "ask the user in plain text" in prompt


# --------------------------------------------------------------------- #
# requires_employee_context                                             #
# --------------------------------------------------------------------- #

class TestRequiresEmployeeContext:
    """Decides whether the orchestrator must short-circuit on missing
    employee_id (avoids asking the LLM to "look up your profile"
    when we have no ID to look up).
    """

    @pytest.mark.parametrize(
        "query",
        [
            "how many pto days do I have left",
            "How many PTO days do I have left for me?",
            "show me my profile",
            "What is my benefits plan?",
            "我还有多少年假?",
            "Can you check my benefits?",
        ],
    )
    def test_personal_queries_require_employee(self, query: str) -> None:
        assert TaskPlanner.requires_employee_context(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "What is the company's PTO policy?",
            "How does the remote work policy work?",
            "What are the rules for WFH?",
            "How many vacation days does a new employee get?",
            "How does sick leave accrual work?",
        ],
    )
    def test_pure_policy_questions_do_not_require_employee(self, query: str) -> None:
        # General policy questions are answered via RAG; no employee_id needed.
        assert TaskPlanner.requires_employee_context(query) is False

    def test_empty_query_returns_false(self) -> None:
        assert TaskPlanner.requires_employee_context("") is False

    def test_employee_id_supplied_skips_short_circuit(self) -> None:
        """If the orchestrator already has an employee_id, a query that
        names that ID (no first-person pronouns) should NOT trigger the
        missing-employee short-circuit — the LLM has everything it
        needs to call ``check_pto_balance(EMP003)`` directly."""
        assert (
            TaskPlanner.requires_employee_context(
                "How many PTO days left for EMP003", employee_id="EMP003"
            )
            is False
        )

    def test_personal_query_with_employee_id_does_not_short_circuit(self) -> None:
        """Personal pronouns + employee_id → still needs tools, not short-circuit."""
        assert (
            TaskPlanner.requires_employee_context(
                "how many PTO days do I have left", employee_id="EMP003"
            )
            is False
        )


class TestShouldUseRagOnlyWithEmployeeId:
    """When an employee_id is supplied, RAG-only must be disabled so the
    LLM is allowed to call identity tools."""

    def test_employee_id_disables_rag_only_for_named_id(self) -> None:
        """``How many PTO days left for EMP003`` has no first-person
        pronouns, but with an employee_id present we need tool calls."""
        assert (
            TaskPlanner().should_use_rag_only(
                "How many PTO days left for EMP003", employee_id="EMP003"
            )
            is False
        )

    def test_employee_id_disables_rag_only_for_personal_query(self) -> None:
        """``How many PTO days do I have`` already disables RAG-only;
        an employee_id keeps it disabled."""
        assert (
            TaskPlanner().should_use_rag_only(
                "How many PTO days do I have", employee_id="EMP003"
            )
            is False
        )


# --------------------------------------------------------------------- #
# Implicit employee resolution                                          #
# --------------------------------------------------------------------- #

class TestExtractEmployeeIdFromQuery:
    """``extract_employee_id_from_query`` is the planner's half of the
    implicit-employee-resolution feature: when the user has not picked
    anyone from the sidebar but the query itself names someone, we
    treat that as an implicit selection. These tests exercise both
    branches (ID regex and name lookup) and the ambiguous / not-found
    fall-throughs."""

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("How many PTO days left for EMP003", "EMP003"),
            ("Show EMP-0042's profile", "EMP-0042"),
            ("emp_007: benefits?", "EMP-007"),
            ("EMP123 PTO balance", "EMP123"),
        ],
    )
    def test_id_regex_matches(self, query: str, expected: str) -> None:
        assert (
            TaskPlanner.extract_employee_id_from_query(query) == expected
        )

    def test_id_regex_case_insensitive(self) -> None:
        assert (
            TaskPlanner.extract_employee_id_from_query("check emp003 balance")
            == "EMP003"
        )

    def test_name_lookup_unique_match(self) -> None:
        """When the callback returns exactly one match, we resolve to it."""

        def fake_lookup(fragment: str):
            assert "carol" in fragment.lower()  # _extract_name_fragment strips stop-words
            return [{"employee_id": "EMP003", "name": "Carol Davis"}]

        assert (
            TaskPlanner.extract_employee_id_from_query(
                "How many PTO days does Carol Davis have?", fake_lookup
            )
            == "EMP003"
        )

    def test_name_lookup_multiple_matches_returns_none(self) -> None:
        """Ambiguous names must NOT be auto-resolved. Return None and let
        the orchestrator ask the user to disambiguate."""

        def fake_lookup(fragment: str):
            return [
                {"employee_id": "EMP010", "name": "John Smith"},
                {"employee_id": "EMP020", "name": "John Doe"},
            ]

        assert (
            TaskPlanner.extract_employee_id_from_query(
                "How many PTO days does John have?", fake_lookup
            )
            is None
        )

    def test_name_lookup_no_matches_returns_none(self) -> None:
        def fake_lookup(fragment: str):
            return []

        assert (
            TaskPlanner.extract_employee_id_from_query(
                "How many PTO days does Foo Bar have?", fake_lookup
            )
            is None
        )

    def test_no_callback_returns_none_for_names(self) -> None:
        """Without a callback we can still resolve IDs but never names."""
        assert (
            TaskPlanner.extract_employee_id_from_query(
                "How many PTO days does Carol Davis have?"
            )
            is None
        )

    def test_empty_query_returns_none(self) -> None:
        assert TaskPlanner.extract_employee_id_from_query("") is None
        assert TaskPlanner.extract_employee_id_from_query(None) is None

    def test_callback_exception_is_swallowed(self) -> None:
        """A buggy / missing data store must NOT crash the orchestrator."""

        def broken(_):
            raise RuntimeError("data store down")

        assert (
            TaskPlanner.extract_employee_id_from_query(
                "How many PTO days does Carol have?", broken
            )
            is None
        )


class TestExtractNameFragment:
    """The name fragment extractor must strip HR phrasing and possessives
    but keep the actual name tokens. Without enough name-like tokens the
    resolver should not engage."""

    @pytest.mark.parametrize(
        "query, expected",
        [
            ("How many PTO days does Carol Davis have?", "Carol Davis"),
            ("Check Carol's profile", "Carol"),
            ("Tell me about Carol Davis", "Carol Davis"),
            ("Show me EMP003 balance", ""),  # no name, just an ID
            ("What is the company's PTO policy?", ""),
            ("How does sick leave accrual work?", ""),
        ],
    )
    def test_name_fragment_extraction(self, query: str, expected: str) -> None:
        assert TaskPlanner._extract_name_fragment(query) == expected
