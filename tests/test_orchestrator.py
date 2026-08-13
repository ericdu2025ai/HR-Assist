"""Unit tests for ``src.agent.orchestrator.AgentOrchestrator``.

These tests stub out both the MCP client and the OpenAI client, so we
can drive ``process_request`` end-to-end without ever leaving the
process. The goal is to cover the orchestrator's wiring, tool-calling
loop, tool-guard fallback, RAG short-circuit, and citation assembly.

We attach a ``FakeMCPClient`` directly to the executor so we never
touch the network; ``_ensure_mcp_connected`` is also patched.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from src.agent.orchestrator import AgentOrchestrator
from src.agent.executor import ToolExecutor, ToolInvocation
from src.agent.planner import TaskPlanner

from tests.conftest import (
    FakeMCPClient,
    FakeOpenAIClient,
    FakeRAGPipeline,
    _FakeResponse,
)


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #

def _tool_call_dict(name: str, arguments: Dict[str, Any], call_id: str = "call_1"):
    """Build an OpenAI tool_call dict in the SDK object shape."""

    class _Fn:
        def __init__(self):
            self.name = name
            self.arguments = arguments

    class _TC:
        def __init__(self):
            self.id = call_id
            self.function = _Fn()

    return _TC()


def _make_orchestrator(
    fake_openai: FakeOpenAIClient,
    chunks: List[Dict[str, Any]] | None = None,
    mcp_tools: List[Dict[str, Any]] | None = None,
    mcp_results: Dict[str, Dict[str, Any]] | None = None,
) -> AgentOrchestrator:
    """Build an orchestrator with both MCP and OpenAI stubbed."""

    rag = FakeRAGPipeline(chunks=chunks or [])
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch.rag_pipeline = rag
    orch.mcp_server_url = "http://localhost:0"
    orch.model = "gpt-4o-mini"
    orch.use_mcp_protocol = True
    orch.max_tool_iterations = 3

    # Replace the OpenAI client so no network calls are made.
    orch.client = fake_openai

    # Wire planner and executor. Planner gets its own client; executor
    # gets a FakeMCPClient so we never touch the network.
    orch.planner = TaskPlanner.__new__(TaskPlanner)
    orch.planner.client = fake_openai
    orch.planner.model = "gpt-4o-mini"

    orch.executor = ToolExecutor(
        mcp_client=FakeMCPClient(tools=mcp_tools or [], call_results=mcp_results or {}),
        max_parallel=4,
    )

    orch._rag_cache = {}
    orch._rag_cache_max = 64

    # Bypass the real MCP connection / tool loading entirely.
    orch._ensure_mcp_connected = _make_async_returning(True)  # type: ignore[assignment]

    return orch


def _make_async_returning(value):
    async def _fn(*args, **kwargs):
        return value
    return _fn


def _final_answer_response(content: str) -> _FakeResponse:
    """A response with no tool calls — terminates the loop."""
    return _FakeResponse(content=content)


def _tool_call_response(name: str, arguments: Dict[str, Any], call_id: str = "call_1") -> _FakeResponse:
    """A response with one tool call."""
    return _FakeResponse(
        content="",
        tool_calls=[_tool_call_dict(name, arguments, call_id=call_id)],
    )


# --------------------------------------------------------------------- #
# Construction                                                           #
# --------------------------------------------------------------------- #

class TestOrchestratorConstruction:
    """Initial wiring of planner, executor, and OpenAI client."""

    def test_capabilities_when_no_mcp_cache(self, fake_openai) -> None:
        orch = _make_orchestrator(fake_openai())
        caps = orch.get_capabilities()
        # Falls back to the static tool list when the executor cache is empty.
        assert "lookup_employee_profile" in caps["tools"]
        assert "check_pto_balance" in caps["tools"]
        assert caps["model"] == "gpt-4o-mini"
        assert caps["rag_enabled"] is True

    def test_capabilities_reflects_executor_cache(self, fake_openai) -> None:
        orch = _make_orchestrator(fake_openai())
        orch.executor._openai_tools_cache = [
            {"function": {"name": "only_one"}},
        ]
        caps = orch.get_capabilities()
        assert caps["tools"] == ["only_one"]


# --------------------------------------------------------------------- #
# Pure policy (RAG-only) flow                                            #
# --------------------------------------------------------------------- #

class TestRagOnlyFlow:
    """When the heuristic classifies the query as RAG-only, no MCP tools run."""

    @pytest.mark.asyncio
    async def test_rag_only_skips_tool_loop(self, fake_openai, fake_rag) -> None:
        chunks = [
            {
                "document_id": "pto-policy",
                "title": "Paid Time Off (PTO) Policy",
                "heading": "Annual Entitlement",
                "content": "Employees accrue 15 days per year.",
                "metadata": {"source": "policies/pto-policy.md", "filename": "pto-policy.md"},
            }
        ]
        client = fake_openai([
            _final_answer_response("Per [Source 1: PTO Policy — Annual Entitlement], "
                                   "you accrue 15 days per year."),
        ])

        orch = _make_orchestrator(client, chunks=chunks)

        result = await orch.process_request(
            query="What is the company's PTO policy?",
        )

        assert "15 days" in result["answer"]
        # References footer was appended because sources_in_answer was populated.
        assert "References" in result["answer"]
        # Two LLM calls: one inside the rag_only branch, one for synthesis.
        assert len(client.calls) == 2
        # No MCP tools were invoked by the LLM, but the orchestrator's
        # pre-loop RAG priming shows up as a system-injected
        # ``search_policy_documents`` invocation so the chat UI / eval
        # trace can see policy retrieval happened.
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["tool"] == "search_policy_documents"
        assert result["tool_calls"][0]["origin"] == "system_injected"
        assert result["tool_calls"][0]["rag_role"] == "pre_loop_priming"
        assert result["metadata"]["mcp_used"] is False
        # tools_used still counts the pre-loop priming because it is a
        # recorded tool call, even though it is system-injected.
        assert result["metadata"]["tools_used"] == 1

    @pytest.mark.asyncio
    async def test_rag_only_with_no_chunks_still_synthesises(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response("I don't have that information."),
        ])

        orch = _make_orchestrator(client, chunks=[])

        result = await orch.process_request(query="What is the policy?")

        assert "don't have" in result["answer"]
        # Citations list is empty because nothing was cited.
        assert result["citations"] == []


# --------------------------------------------------------------------- #
# Tool-calling loop                                                      #
# --------------------------------------------------------------------- #

class TestToolCallingLoop:
    """Exercise the native tool-calling flow end-to-end."""

    @pytest.mark.asyncio
    async def test_executes_tool_and_returns_final_answer(self, fake_openai) -> None:
        client = fake_openai([
            # First LLM turn: emits one tool call.
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            # Second LLM turn (synthesizer): returns the final answer.
            _final_answer_response("You have 8 PTO days available per the tool result."),
        ])

        mcp_results = {
            "check_pto_balance": {
                "success": True,
                "employee_name": "Alice Johnson",
                "available_days": 8,
            },
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "Check PTO",
             "inputSchema": {"type": "object", "properties": {"employee_id": {"type": "string"}}}}
        ]

        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )

        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )

        assert "8 PTO days" in result["answer"]
        # The tool call is recorded.
        tools = [tc["tool"] for tc in result["tool_calls"]]
        assert "check_pto_balance" in tools
        # The trace records the LLM iterations and the executed tool.
        steps = {t["step"] for t in result["trace"]}
        assert "llm_iteration" in steps
        assert "tool_executed" in steps

    @pytest.mark.asyncio
    async def test_drops_tool_call_noise_and_retries(self, fake_openai) -> None:
        """When the LLM returns empty content with no tool calls, force a retry.

        Use a personal query so the planner routes through the tool-calling
        branch (not the rag_only branch) — that's where the noise-drop +
        retry logic lives.
        """
        client = fake_openai([
            _final_answer_response(""),       # empty content, no tool calls
            _final_answer_response("Clean answer."),
        ])

        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]
        orch = _make_orchestrator(client, mcp_tools=mcp_tools)

        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )

        assert "Clean answer" in result["answer"]
        steps = [t["step"] for t in result["trace"]]
        assert "tool_call_noise_dropped" in steps

    @pytest.mark.asyncio
    async def test_handles_max_iterations(self, fake_openai) -> None:
        """If the model keeps emitting tool calls, the loop terminates and forces a final answer."""
        client = fake_openai([
            # All scripted responses are tool calls; after max_tool_iterations
            # the orchestrator falls back to a tool_choice="none" forced answer.
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            # Forced final answer after loop exhaustion.
            _final_answer_response("Forced final answer after iteration cap."),
        ])

        mcp_results = {
            "check_pto_balance": {"success": True, "available_days": 8},
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]

        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )
        # Tighten the cap so the test stays fast.
        orch.max_tool_iterations = 2

        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )

        # Forced answer is what the user sees.
        assert "Forced final answer" in result["answer"]
        steps = [t["step"] for t in result["trace"]]
        assert "final_answer_forced" in steps


# --------------------------------------------------------------------- #
# Tool-guard fallback                                                    #
# --------------------------------------------------------------------- #

class TestToolGuardFallback:
    """The orchestrator must force-call mandatory tools the LLM skipped."""

    @pytest.mark.asyncio
    async def test_tool_guard_runs_when_llm_skipped_required_tool(self, fake_openai) -> None:
        # The LLM responds with no tool call even though the query needs PTO.
        # The tool guard should then run check_pto_balance.
        client = fake_openai([
            _final_answer_response("Here's what I found."),
            # The synthesis call (no tool_choice, just plain synthesis).
            _final_answer_response("Final answer referencing the tool result."),
        ])

        mcp_results = {
            "check_pto_balance": {"success": True, "available_days": 8},
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]

        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )

        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )

        # The tool guard fired and recorded the call.
        tool_steps = [t for t in result["trace"] if t["step"] == "tool_guard_executed"]
        assert tool_steps, "Expected tool_guard_executed step in trace"
        assert tool_steps[0]["tool"] == "check_pto_balance"
        # And the invocations list contains that tool.
        tools = [tc["tool"] for tc in result["tool_calls"]]
        assert "check_pto_balance" in tools

        # ---- New origin tagging: every *actionable* step carries an
        # `origin` field so the UI can group LLM-driven vs
        # system-injected steps cleanly for evaluators. Pure
        # bookkeeping steps (start, mcp_connection, rag_*, synthesis,
        # llm_iteration) don't need an origin — they're not "who did
        # what", they're "what happened".
        ACTIONABLE = {"tool_executed", "tool_guard_executed",
                      "final_answer_forced", "synthesis_short_circuit"}
        for s in result["trace"]:
            if s["step"] in ACTIONABLE:
                assert s.get("origin") in (
                    "llm_issued", "system_injected", "llm_short_circuit",
                ), f"Missing origin on step: {s}"
        # The guard-injected step must be marked system-injected.
        guard_steps = [s for s in result["trace"]
                       if s["step"] == "tool_guard_executed"]
        assert guard_steps, "Expected tool_guard_executed in trace"
        assert guard_steps[0]["origin"] == "system_injected"
        assert guard_steps[0].get("required_by_policy") == ["check_pto_balance"]
        # Every guard step surfaces the policy bookkeeping the
        # evaluator needs to verify the guard fired for the right reason.
        for s in guard_steps:
            assert "required_by_policy" in s
            assert "called_by_llm" in s
            assert "missing" in s

    @pytest.mark.asyncio
    async def test_origin_tag_on_normal_tool_executed(self, fake_openai) -> None:
        """When the LLM itself calls a tool, the step must be tagged
        ``llm_issued`` (not system-injected)."""
        client = fake_openai([
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            _final_answer_response("You have 8 days."),
        ])
        mcp_results = {
            "check_pto_balance": {"success": True, "available_days": 8},
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]
        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )
        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )
        executed = [s for s in result["trace"] if s["step"] == "tool_executed"]
        assert executed, "Expected a tool_executed step"
        # ``tool_executed`` also covers the orchestrator's pre-loop
        # RAG priming (which is system-injected). Pick the LLM-issued
        # one specifically rather than asserting on ``executed[0]``.
        llm_executed = [s for s in executed if s.get("origin") == "llm_issued"]
        assert llm_executed, "Expected an LLM-issued tool_executed step"
        assert llm_executed[0]["tool"] == "check_pto_balance"

    @pytest.mark.asyncio
    async def test_guard_summary_step_when_llm_covered_all_required(
        self, fake_openai
    ) -> None:
        """When the LLM satisfied every mandatory tool the policy
        requires, the guard still emits a single summary step tagged
        ``system_injected`` + ``summary_only=True`` so the trace
        shows that the guard *considered* the policy but didn't need
        to inject anything."""
        client = fake_openai([
            _tool_call_response("check_pto_balance", {"employee_id": "EMP001"}),
            _final_answer_response("You have 8 PTO days."),
        ])
        mcp_results = {"check_pto_balance": {"success": True, "available_days": 8}}
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]
        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )
        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP001",
        )
        summary = [
            s for s in result["trace"]
            if s["step"] == "tool_guard_executed" and s.get("summary_only")
        ]
        assert summary, "Expected a summary-only guard step"
        assert summary[0]["origin"] == "system_injected"
        assert summary[0]["required_by_policy"] == ["check_pto_balance"]
        assert summary[0]["missing"] == []
        assert summary[0]["injected"] == []

    @pytest.mark.asyncio
    async def test_tool_guard_skipped_when_no_employee_id(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response("Done."),
        ])
        orch = _make_orchestrator(client)
        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id=None,
        )
        # No employee_id → tool guard cannot fill default args → no calls.
        assert result["tool_calls"] == []


# --------------------------------------------------------------------- #
# Employee-not-found short-circuit                                       #
# --------------------------------------------------------------------- #

class TestEmployeeNotFound:
    """When all employee-lookup tools return 'not found', short-circuit."""

    @pytest.mark.asyncio
    async def test_short_circuit_message(self, fake_openai) -> None:
        client = fake_openai([
            _tool_call_response("check_pto_balance", {"employee_id": "EMP999"}),
            _final_answer_response("unused"),
        ])

        mcp_results = {
            "check_pto_balance": {"success": False, "error": "Employee not found"},
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]

        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )

        result = await orch.process_request(
            query="How many PTO days do I have?",
            employee_id="EMP999",
        )

        assert "could not find" in result["answer"]
        assert "EMP999" in result["answer"]
        assert result["citations"] == []
        steps = [t["step"] for t in result["trace"]]
        assert "synthesis_short_circuit" in steps


# --------------------------------------------------------------------- #
# Resend-hint metadata on short-circuit                                 #
# --------------------------------------------------------------------- #

class TestShortCircuitResendHints:
    """When the orchestrator short-circuits because the user has not
    picked an employee, the response metadata must include enough
    context for the frontend to offer a one-click Resend button
    instead of forcing the user to retype.

    See PR description for ``last_query`` / ``pending_employee_required``.
    """

    @pytest.mark.asyncio
    async def test_missing_employee_short_circuit_exposes_last_query(self, fake_openai) -> None:
        """First-person query without an employee → metadata carries
        the original query and the ``pending_employee_required`` flag."""
        client = fake_openai([])  # the LLM must NOT be called
        orch = _make_orchestrator(client)
        result = await orch.process_request(
            query="How many PTO days do I have left this year?",
        )

        assert result["metadata"]["short_circuit"] is True
        assert result["metadata"]["short_circuit_reason"] == "missing_employee_id"
        assert result["metadata"]["last_query"] == (
            "How many PTO days do I have left this year?"
        )
        assert result["metadata"].get("pending_employee_required") is True
        # Sanity: no tools were used → no LLM cost.
        assert result["metadata"]["tools_used"] == 0

    @pytest.mark.asyncio
    async def test_ambiguous_name_short_circuit_exposes_last_query_and_candidates(self, fake_openai) -> None:
        """Ambiguous name resolution also surfaces the original query
        plus the candidate list so the frontend can pre-fill a one-click
        resend."""

        def fake_find(name_query):
            return [
                {"employee_id": "EMP010", "name": "John Smith",
                 "department": "Engineering"},
                {"employee_id": "EMP020", "name": "John Doe",
                 "department": "Sales"},
            ]

        client = fake_openai([])
        orch = _make_orchestrator(client)
        # Patch the data store so we don't touch disk.
        from src.mcp_server.tools import MockDataStore
        original = MockDataStore.find_employees_by_name
        MockDataStore.find_employees_by_name = staticmethod(fake_find)
        try:
            result = await orch.process_request(
                query="How many PTO days does John have?"
            )
        finally:
            MockDataStore.find_employees_by_name = original

        meta = result["metadata"]
        assert meta["short_circuit"] is True
        assert meta["short_circuit_reason"] == "ambiguous_employee_name"
        assert meta["last_query"] == "How many PTO days does John have?"
        assert meta["pending_employee_required"] is True
        # Candidates must be a list of dicts with employee_id + name.
        cands = meta.get("candidate_employees") or []
        assert {c["employee_id"] for c in cands} == {"EMP010", "EMP020"}


# --------------------------------------------------------------------- #
# Implicit employee resolution                                          #
# --------------------------------------------------------------------- #

class TestImplicitEmployeeResolution:
    """When the user has not selected an employee from the sidebar but
    the query itself names one, the orchestrator must treat that as an
    implicit selection and proceed. These tests cover the four
    resolution outcomes:

    * explicit ID in the message → resolved via regex
    * unambiguous name → resolved via data-store lookup
    * ambiguous name → deterministic short-circuit, no LLM cost
    * no match → fall through to the existing "please pick an employee"
      short-circuit
    """

    @pytest.mark.asyncio
    async def test_id_in_query_is_resolved_and_used_for_tool(self, fake_openai) -> None:
        """``How many PTO days left for EMP003`` without sidebar selection
        must call ``check_pto_balance(EMP003)``."""
        client = fake_openai([
            _tool_call_response(
                "check_pto_balance", {"employee_id": "EMP003", "year": 2026}
            ),
            _final_answer_response("Carol Davis has 2 PTO days."),
        ])
        mcp_results = {
            "check_pto_balance": {
                "success": True, "available_days": 2, "employee_id": "EMP003"
            }
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]
        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )
        result = await orch.process_request(
            query="How many PTO days left for EMP003"
        )
        # No "please select an employee" — we resolved.
        assert "select an employee" not in result["answer"].lower()
        assert result["metadata"].get("short_circuit") is not True
        # Trace records the implicit resolution.
        steps = [t["step"] for t in result["trace"]]
        assert "implicit_employee_resolution" in steps
        resolution = next(
            t for t in result["trace"]
            if t["step"] == "implicit_employee_resolution"
        )
        assert resolution["status"] == "resolved"
        assert resolution["employee_id"] == "EMP003"
        assert resolution["via"] == "id_regex"

    @pytest.mark.asyncio
    async def test_unambiguous_name_in_query_is_resolved(self, fake_openai) -> None:
        """``How many PTO days does Carol Davis have?`` (no sidebar)
        must resolve to EMP003 via the data store and call tools."""

        # Patch the orchestrator's data-store resolver to return a
        # single deterministic match without touching disk.
        def fake_find(name_query):
            return [{"employee_id": "EMP003", "name": "Carol Davis"}]

        client = fake_openai([
            _tool_call_response(
                "check_pto_balance", {"employee_id": "EMP003", "year": 2026}
            ),
            _final_answer_response("Carol Davis has 2 PTO days."),
        ])
        mcp_results = {
            "check_pto_balance": {"success": True, "available_days": 2}
        }
        mcp_tools = [
            {"name": "check_pto_balance", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}}
        ]
        orch = _make_orchestrator(
            client, mcp_tools=mcp_tools, mcp_results=mcp_results
        )
        # Monkey-patch the resolver's data-store lookup so we don't
        # need the real mock_data directory.
        from src.mcp_server.tools import MockDataStore
        original = MockDataStore.find_employees_by_name
        MockDataStore.find_employees_by_name = staticmethod(fake_find)
        try:
            result = await orch.process_request(
                query="How many PTO days does Carol Davis have?"
            )
        finally:
            MockDataStore.find_employees_by_name = original

        assert "please select" not in result["answer"].lower()
        steps = [t["step"] for t in result["trace"]]
        assert "implicit_employee_resolution" in steps
        resolution = next(
            t for t in result["trace"]
            if t["step"] == "implicit_employee_resolution"
        )
        assert resolution["status"] == "resolved"
        assert resolution["employee_id"] == "EMP003"
        assert resolution["matched_name"] == "Carol Davis"

    @pytest.mark.asyncio
    async def test_ambiguous_name_short_circuits(self, fake_openai) -> None:
        """Multiple employees matching the name fragment must produce a
        deterministic disambiguation request — no guessing."""

        def fake_find(name_query):
            return [
                {"employee_id": "EMP010", "name": "John Smith",
                 "department": "Engineering"},
                {"employee_id": "EMP020", "name": "John Doe",
                 "department": "Sales"},
            ]

        # No LLM responses registered — if the orchestrator tried to
        # call the model this would explode. We rely on the
        # short-circuit path which never reaches the LLM.
        client = fake_openai([])
        orch = _make_orchestrator(client)
        from src.mcp_server.tools import MockDataStore
        original = MockDataStore.find_employees_by_name
        MockDataStore.find_employees_by_name = staticmethod(fake_find)
        try:
            result = await orch.process_request(
                query="How many PTO days does John have?"
            )
        finally:
            MockDataStore.find_employees_by_name = original

        assert result["metadata"].get("short_circuit") is True
        assert result["metadata"].get("short_circuit_reason") == "ambiguous_employee_name"
        # Both candidates should appear in the answer.
        assert "EMP010" in result["answer"]
        assert "EMP020" in result["answer"]
        assert "John Smith" in result["answer"]
        assert "John Doe" in result["answer"]

    @pytest.mark.asyncio
    async def test_first_person_query_still_short_circuits(self, fake_openai) -> None:
        """``How many PTO days do I have?`` is about the user themselves,
        not another named person — the resolver must NOT engage and the
        existing "please pick an employee" short-circuit must fire."""

        def fake_find(name_query):
            raise AssertionError("name lookup should not run for first-person")

        client = fake_openai([])
        orch = _make_orchestrator(client)
        from src.mcp_server.tools import MockDataStore
        original = MockDataStore.find_employees_by_name
        MockDataStore.find_employees_by_name = staticmethod(fake_find)
        try:
            result = await orch.process_request(
                query="How many PTO days do I have?"
            )
        finally:
            MockDataStore.find_employees_by_name = original

        assert result["metadata"].get("short_circuit") is True
        assert result["metadata"].get("short_circuit_reason") == "missing_employee_id"
        # The implicit resolution step should NOT appear — we skipped it.
        steps = [t["step"] for t in result["trace"]]
        assert "implicit_employee_resolution" not in steps

    @pytest.mark.asyncio
    async def test_pure_policy_query_does_not_engage_resolver(self, fake_openai) -> None:
        """``What is the company's PTO policy?`` contains no person. The
        resolver must NOT engage; RAG-only path takes over."""

        def fake_find(name_query):
            raise AssertionError("name lookup should not run for pure policy")

        client = fake_openai([
            _final_answer_response(
                "The PTO policy offers 15/20/25 days by tenure."
            )
        ])
        orch = _make_orchestrator(client)
        from src.mcp_server.tools import MockDataStore
        original = MockDataStore.find_employees_by_name
        MockDataStore.find_employees_by_name = staticmethod(fake_find)
        try:
            result = await orch.process_request(
                query="What is the company's PTO policy?"
            )
        finally:
            MockDataStore.find_employees_by_name = original

        steps = [t["step"] for t in result["trace"]]
        assert "implicit_employee_resolution" not in steps


# --------------------------------------------------------------------- #
# Citation assembly                                                      #
# --------------------------------------------------------------------- #

class TestCitationAssembly:
    """End-to-end test that in-body citations produce a References footer."""

    @pytest.mark.asyncio
    async def test_references_footer_added(self, fake_openai) -> None:
        chunks = [
            {
                "document_id": "pto-policy",
                "title": "PTO Policy",
                "heading": "Annual Entitlement",
                "content": "You accrue 15 days.",
                "metadata": {"source": "policies/pto-policy.md", "filename": "pto-policy.md"},
            },
            {
                "document_id": "remote-work-policy",
                "title": "Remote Work Policy",
                "heading": "Eligibility",
                "content": "Remote work requires manager approval.",
                "metadata": {"source": "policies/remote-work-policy.md", "filename": "remote-work-policy.md"},
            },
        ]
        # Synthesizer answer cites both sources in the body.
        body = (
            "Per [Source 1: PTO Policy — Annual Entitlement] and "
            "[Source 2: Remote Work Policy — Eligibility], here's the answer."
        )
        client = fake_openai([_final_answer_response(body)])

        orch = _make_orchestrator(client, chunks=chunks)

        result = await orch.process_request(query="What is the policy?")

        # References footer present and uses filenames.
        assert "**References:**" in result["answer"]
        assert "Source 1: pto-policy.md" in result["answer"]
        assert "Source 2: remote-work-policy.md" in result["answer"]

        # Citations list contains both sources with snippet metadata.
        assert len(result["citations"]) == 2
        assert {c["source_number"] for c in result["citations"]} == {1, 2}
        for c in result["citations"]:
            assert c["snippet"]  # populated
            assert c["filename"]  # populated

    @pytest.mark.asyncio
    async def test_no_footer_when_no_sources_cited(self, fake_openai) -> None:
        chunks = [
            {
                "document_id": "pto-policy",
                "title": "PTO Policy",
                "heading": "Annual Entitlement",
                "content": "You accrue 15 days.",
                "metadata": {"source": "policies/pto-policy.md", "filename": "pto-policy.md"},
            }
        ]
        client = fake_openai([
            _final_answer_response("I don't have that information."),
        ])
        orch = _make_orchestrator(client, chunks=chunks)
        result = await orch.process_request(query="Anything")
        assert "**References:**" not in result["answer"]
        assert result["citations"] == []


# --------------------------------------------------------------------- #
# RAG fallback when neither pre-loop nor LLM produced chunks             #
# --------------------------------------------------------------------- #

class TestRagRetrievalFallback:
    """If the LLM does not call ``search_policy_documents`` and the pre-loop
    retrieval returns nothing, we still re-retrieve from the RAG pipeline
    before synthesis."""

    @pytest.mark.asyncio
    async def test_rag_source_fallback(self, fake_openai) -> None:
        chunks = [
            {
                "document_id": "pto-policy",
                "title": "PTO Policy",
                "heading": "Annual Entitlement",
                "content": "...",
                "metadata": {"source": "policies/pto-policy.md", "filename": "pto-policy.md"},
            }
        ]
        # Two-call flow: tool-loop final answer, then synthesis.
        client = fake_openai([
            _final_answer_response("answer"),
            _final_answer_response("[Source 1: PTO Policy — Annual Entitlement] detail"),
        ])
        orch = _make_orchestrator(client, chunks=[])
        # First call: chunks empty (pre-loop miss).
        # We then need the post-loop retrieval to populate. The orchestrator
        # calls `_retrieve_rag_once` again; our FakeRAGPipeline still returns
        # nothing by default, so we override after construction.
        orch.rag_pipeline = FakeRAGPipeline(chunks=chunks)

        result = await orch.process_request(
            query="general PTO policy",
        )

        # Source should be either pre_loop or fallback_post_loop.
        assert result["metadata"]["rag_source"] in {"pre_loop", "fallback_post_loop"}


# --------------------------------------------------------------------- #
# Stripping tool-call artifacts                                          #
# --------------------------------------------------------------------- #

class TestStripToolCallArtifacts:
    """The orchestrator must strip pseudo-XML tool-call markers from replies."""

    @pytest.mark.asyncio
    async def test_strips_dsml_pseudo_xml(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response(
                "Here is the answer.\n<|DSML|>tool_calls>ignore this</tool_calls>"
            ),
        ])
        orch = _make_orchestrator(client)
        result = await orch.process_request(query="What is PTO?")
        assert "<|DSML|>" not in result["answer"]
        assert "Here is the answer" in result["answer"]

    @pytest.mark.asyncio
    async def test_strips_python_tag(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response(
                "Good answer.<|python_tag|>print('hi')<|/python_tag|>"
            ),
        ])
        orch = _make_orchestrator(client)
        result = await orch.process_request(query="What is PTO?")
        assert "<|python_tag|>" not in result["answer"]
        assert "Good answer" in result["answer"]

    @pytest.mark.asyncio
    async def test_strips_tool_call_marker(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response("Answer.<|tool_call|>oops"),
        ])
        orch = _make_orchestrator(client)
        result = await orch.process_request(query="x")
        assert "<|tool_call|>" not in result["answer"]


# --------------------------------------------------------------------- #
# Conversation history                                                   #
# --------------------------------------------------------------------- #

class TestConversationHistory:
    @pytest.mark.asyncio
    async def test_history_included_in_initial_messages(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response("ok"),
        ])
        orch = _make_orchestrator(client)

        history = [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
        ]

        result = await orch.process_request(
            query="follow up",
            conversation_history=history,
        )

        # First LLM call should include both the system prompt, history,
        # the user turn, and (because no RAG chunks) nothing else.
        first_call_messages = client.calls[0]["messages"]
        roles = [m["role"] for m in first_call_messages]
        assert roles[0] == "system"
        assert "user" in roles
        assert "assistant" in roles
        # The history turns are present verbatim.
        joined = "\n".join(m["content"] for m in first_call_messages if m.get("content"))
        assert "earlier question" in joined
        assert "earlier answer" in joined


# --------------------------------------------------------------------- #
# Helpers (private)                                                      #
# --------------------------------------------------------------------- #

class TestInternalHelpers:
    """Cover the small pure helpers as units."""

    def test_extract_employee_context_returns_empty_when_no_profile_call(self):
        invocations: List[ToolInvocation] = []
        ctx = AgentOrchestrator._extract_employee_context(invocations)
        assert ctx == {}

    def test_extract_employee_context_returns_employee_dict(self):
        invocations = [
            ToolInvocation(
                tool="lookup_employee_profile",
                arguments={"employee_id": "EMP001"},
                result={"success": True, "employee": {"name": "Alice"}},
                success=True,
                latency_ms=1,
            ),
        ]
        ctx = AgentOrchestrator._extract_employee_context(invocations)
        assert ctx == {"name": "Alice"}

    def test_strip_tool_call_artifacts_passthrough(self):
        assert AgentOrchestrator._strip_tool_call_artifacts("plain text") == "plain text"

    def test_strip_tool_call_artifacts_empty(self):
        assert AgentOrchestrator._strip_tool_call_artifacts("") == ""

    def test_chunks_from_tool_result_handles_missing_keys(self):
        out = AgentOrchestrator._chunks_from_tool_result({"results": [{}]})
        assert len(out) == 1
        assert out[0]["score"] == 0
        assert out[0]["metadata"] == {}

    def test_chunks_from_tool_result_handles_non_dict_result(self):
        assert AgentOrchestrator._chunks_from_tool_result("not a dict") == []

    def test_parse_body_section_names_extracts_headings(self):
        text = "Per [Source 1: PTO Policy — Annual Entitlement] and [Source 2: filename — Section 2.1]"
        sections = AgentOrchestrator._parse_body_section_names(text)
        assert sections.get(1) == "Annual Entitlement"
        assert sections.get(2) == "Section 2.1"

    def test_parse_body_section_names_ignores_trailing_punctuation(self):
        text = "Per [Source 1: PTO Policy — this is a sentence.]"
        assert 1 not in AgentOrchestrator._parse_body_section_names(text)

    def test_parse_body_section_names_ignores_bare_filename(self):
        text = "Per [Source 1: pto-policy.md]"
        assert AgentOrchestrator._parse_body_section_names(text) == {}

    def test_detect_employee_not_found_returns_false_for_no_id(self):
        assert AgentOrchestrator._detect_employee_not_found([], None) is False

    def test_detect_employee_not_found_returns_false_when_no_relevant_calls(self):
        inv = ToolInvocation(
            tool="search_policy_documents",
            arguments={},
            result={"success": True},
            success=True,
            latency_ms=1,
        )
        assert AgentOrchestrator._detect_employee_not_found([inv], "EMP001") is False

    def test_detect_employee_not_found_true_when_all_failed(self):
        inv = ToolInvocation(
            tool="lookup_employee_profile",
            arguments={"employee_id": "EMP999"},
            result={"success": False, "error": "Employee not found"},
            success=False,
            latency_ms=1,
        )
        assert AgentOrchestrator._detect_employee_not_found([inv], "EMP999") is True

    def test_detect_employee_not_found_false_when_any_succeeded(self):
        ok = ToolInvocation(
            tool="lookup_employee_profile",
            arguments={"employee_id": "EMP001"},
            result={"success": True, "employee": {"name": "Alice"}},
            success=True,
            latency_ms=1,
        )
        bad = ToolInvocation(
            tool="check_pto_balance",
            arguments={},
            result={"success": False, "error": "Employee not found"},
            success=False,
            latency_ms=1,
        )
        assert AgentOrchestrator._detect_employee_not_found([ok, bad], "EMP001") is False

    def test_build_user_turn_includes_employee_id(self):
        orch = AgentOrchestrator.__new__(AgentOrchestrator)
        msg = orch._build_user_turn("how many PTO days", "EMP001")
        assert "EMP001" in msg
        assert "how many PTO days" in msg

    def test_build_user_turn_without_employee_id(self):
        orch = AgentOrchestrator.__new__(AgentOrchestrator)
        msg = orch._build_user_turn("what is the policy", None)
        assert "what is the policy" in msg
        assert "Employee ID" not in msg

    def test_mandatory_tools_for_pto_query(self):
        orch = AgentOrchestrator.__new__(AgentOrchestrator)
        assert orch._mandatory_tools("how many PTO days") == ["check_pto_balance"]

    def test_mandatory_tools_for_remote_query(self):
        orch = AgentOrchestrator.__new__(AgentOrchestrator)
        tools = orch._mandatory_tools("can I work from home?")
        assert "lookup_employee_profile" in tools
        assert "check_policy_compliance" in tools

    def test_mandatory_tools_empty_for_unrelated_query(self):
        orch = AgentOrchestrator.__new__(AgentOrchestrator)
        assert orch._mandatory_tools("foo bar baz") == []

    def test_default_args_for_known_tools(self):
        assert AgentOrchestrator._default_args_for(
            "lookup_employee_profile", "EMP001"
        ) == {"employee_id": "EMP001"}
        assert AgentOrchestrator._default_args_for(
            "check_pto_balance", "EMP001"
        ) == {"employee_id": "EMP001", "year": 2026}

    def test_default_args_for_unknown_tool_returns_none(self):
        assert AgentOrchestrator._default_args_for("no_such_tool", "EMP001") is None

    def test_format_rag_context_empty_chunks(self):
        assert AgentOrchestrator._format_rag_context([]) == ""

    def test_format_rag_context_with_chunks(self):
        chunks = [{
            "title": "T", "heading": "H", "content": "C",
        }]
        out = AgentOrchestrator._format_rag_context(chunks)
        assert "[Source 1:" in out
        assert "Section: H" in out
        assert "C" in out

    def test_process_request_sync_runs_async_coroutine(self, fake_openai) -> None:
        client = fake_openai([_final_answer_response("sync answer")])
        orch = _make_orchestrator(client)
        result = orch.process_request_sync(query="anything")
        assert "sync answer" in result["answer"]


# --------------------------------------------------------------------- #
# MCP connection failure                                                 #
# --------------------------------------------------------------------- #

class TestMcpConnection:
    @pytest.mark.asyncio
    async def test_connection_failure_falls_back_to_rag_only(self, fake_openai) -> None:
        client = fake_openai([
            _final_answer_response("answer without tools"),
        ])
        orch = _make_orchestrator(client)
        orch._ensure_mcp_connected = _make_async_returning(False)  # type: ignore[assignment]

        result = await orch.process_request(query="how many PTO days")

        # Even with an employee_id, no MCP tool calls because connection failed
        # AND the planner decided to route to RAG-only for a non-personal query.
        assert result["metadata"]["mcp_connected"] is False


# --------------------------------------------------------------------- #
# RAG pre-loop audit trail                                              #
# --------------------------------------------------------------------- #

class TestRagPreLoopAuditTrail:
    """The orchestrator's pre-loop RAG priming is recorded in the trace
    as a system-injected ``tool_executed(search_policy_documents)`` event
    so evaluators can see policy retrieval happened even when the LLM
    itself decides not to call the tool."""

    @pytest.mark.asyncio
    async def test_pre_loop_records_search_policy_documents(
        self, fake_openai, fake_mcp, fake_rag
    ) -> None:
        # Mirror the "Remote Work Eligibility" flow: RAG returns 3 chunks
        # on the pre-loop call, the LLM calls lookup + compliance but
        # never calls search_policy_documents itself.
        chunks = [
            {
                "document_id": "remote-work-policy.html",
                "title": "remote-work-policy.html",
                "heading": "2.2 Work Arrangement Types",
                "content": "Fully remote, hybrid, occasional remote.",
                "score": 0.91,
            },
            {
                "document_id": "remote-work-policy.html",
                "title": "remote-work-policy.html",
                "heading": "7.2 Request Timeline",
                "content": "Occasional: 2 business days; permanent: 30 days.",
                "score": 0.84,
            },
            {
                "document_id": "remote-work-policy.html",
                "title": "remote-work-policy.html",
                "heading": "Introduction",
                "content": "90-day tenure requirement.",
                "score": 0.77,
            },
        ]
        mcp_tools = [
            {"name": "lookup_employee_profile", "description": "lookup",
             "inputSchema": {"type": "object",
                             "properties": {"employee_id": {"type": "string"}},
                             "required": ["employee_id"]}},
            {"name": "check_policy_compliance", "description": "check",
             "inputSchema": {"type": "object",
                             "properties": {"employee_id": {"type": "string"},
                                            "policy_area": {"type": "string"}},
                             "required": ["employee_id", "policy_area"]}},
            {"name": "search_policy_documents", "description": "search",
             "inputSchema": {"type": "object",
                             "properties": {"query": {"type": "string"},
                                            "top_k": {"type": "integer"}},
                             "required": ["query"]}},
        ]
        mcp_results = {
            "lookup_employee_profile": {"success": True, "employee_id": "EMP005",
                                        "name": "Emma", "hire_date": "2021-09-01"},
            "check_policy_compliance": {"success": True, "employee_id": "EMP005",
                                        "policy_area": "remote_work",
                                        "compliant": True,
                                        "checks": {"tenure": True,
                                                   "eligible_work_arrangement": True,
                                                   "remote_work_setup": False}},
        }

        client = fake_openai([
            _tool_call_response(
                "lookup_employee_profile", {"employee_id": "EMP005"}
            ),
            _tool_call_response(
                "check_policy_compliance",
                {"employee_id": "EMP005", "policy_area": "remote_work"},
                call_id="call_2",
            ),
            _final_answer_response(
                "Emma (EMP005) is currently eligible to request a remote work arrangement."
            ),
        ])
        orch = _make_orchestrator(
            client, chunks=chunks, mcp_tools=mcp_tools, mcp_results=mcp_results,
        )

        result = await orch.process_request(
            query="Remote Work Eligibility",
            employee_id="EMP005",
        )

        tool_records = [s for s in result["trace"] if s.get("step") == "tool_executed"]
        rag_records = [
            s for s in tool_records if s.get("tool") == "search_policy_documents"
        ]

        # Trace must record the pre-loop policy retrieval as a tool call,
        # attributed to the orchestrator (not the LLM).
        assert rag_records, (
            "trace must contain a search_policy_documents tool record; got tools: "
            + repr([t.get("tool") for t in tool_records])
        )
        pre_loop = [r for r in rag_records if r.get("rag_role") == "pre_loop_priming"]
        assert pre_loop, (
            "pre-loop priming record missing; rag_roles seen: "
            + repr([r.get("rag_role") for r in rag_records])
        )
        assert pre_loop[0]["origin"] == "system_injected"
        assert pre_loop[0]["chunks_retrieved"] == len(chunks)
        # Final synthesizer used the pre-loop chunks (LLM never overrode).
        assert result["metadata"]["rag_source"] == "pre_loop"
        assert result["metadata"]["chunks_retrieved"] == len(chunks)

        # The same pre-loop retrieval must also surface in the
        # ``tool_calls`` payload (returned to the chat UI as a chip),
        # attributed to the orchestrator so the frontend can distinguish
        # it from any LLM-issued calls.
        tc_tools = [tc["tool"] for tc in result["tool_calls"]]
        tc_search = [
            tc for tc in result["tool_calls"]
            if tc["tool"] == "search_policy_documents"
        ]
        assert "search_policy_documents" in tc_tools, (
            "tool_calls must surface the pre-loop policy retrieval; got: "
            + repr(tc_tools)
        )
        # At least one of them should be system-injected (the pre-loop).
        sys_inj_search = [
            tc for tc in tc_search if tc.get("origin") == "system_injected"
        ]
        assert sys_inj_search, (
            "expected system-injected search_policy_documents in tool_calls; "
            "origins seen: " + repr([tc.get("origin") for tc in tc_search])
        )
        assert sys_inj_search[0].get("rag_role") == "pre_loop_priming"

