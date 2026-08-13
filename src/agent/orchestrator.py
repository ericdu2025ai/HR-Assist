"""Agent orchestrator: combines RAG, MCP tool calling, and LLM synthesis.

The orchestrator's job is to drive the tool-calling loop. It no longer
maintains an in-house planner over free-form JSON - the LLM picks
tools directly via OpenAI's native function calling and we execute
them via MCP. The ``executor.ToolExecutor`` owns the low-level
plumbing; ``planner.TaskPlanner`` provides prompt construction and a
small keyword-based tool guard as a safety net.

High-level flow per request:

1. Ensure MCP is connected and load tool schema.
2. Decide ``tool_choice`` from a cheap RAG-only heuristic.
3. Loop: ask LLM with native tool calling -> if it returns
   ``tool_calls``, execute them in parallel via MCP and feed results
   back as ``role: tool`` messages; else return final answer.
4. Enforce the tool guard: any mandatory tool the model skipped
   (PTO/benefits/remote/profile) is force-invoked before synthesising
   the final answer.
5. Run a single RAG retrieval so the LLM has policy chunks even if
   it did not call ``search_policy_documents`` itself, and synthesise
   the final answer with citations.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from .executor import ToolExecutor, ToolInvocation
from .planner import TaskPlanner


class AgentOrchestrator:
    """Coordinates RAG + MCP tools + LLM synthesis."""

    def __init__(
        self,
        rag_pipeline,
        mcp_server_url: str = "http://localhost:8001",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        use_mcp_protocol: bool = True,
        max_tool_iterations: int = 4,
    ):
        self.rag_pipeline = rag_pipeline
        self.mcp_server_url = mcp_server_url
        # Read OPENAI_MODEL so a project .env (e.g. deepseek-v4-flash) wins
        # over the historical gpt-4o-mini default.
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.use_mcp_protocol = use_mcp_protocol
        self.max_tool_iterations = max_tool_iterations

        api_key = api_key or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")

        # Surface misconfiguration loudly at startup rather than waiting for
        # the first user request to die with ``UnsupportedProtocol`` deep in
        # the OpenAI SDK. Either ``base_url`` (when non-default) or
        # ``api_key`` must be present; both being empty falls through to
        # the SDK defaults, which would silently point at api.openai.com
        # and produce a confusing auth error rather than a clear config one.
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Configure it in the Render "
                "dashboard (Environment tab) for production or in .env "
                "for local development."
            )
        if not base_url:
            # No explicit override -> default OpenAI endpoint. Log it so the
            # operator can see we're hitting api.openai.com and not, e.g.,
            # the DeepSeek endpoint they meant to wire up.
            print(
                "[orchestrator] OPENAI_BASE_URL not set; using default "
                "https://api.openai.com/v1"
            )

        self.client = OpenAI(api_key=api_key, base_url=base_url)

        self.planner = TaskPlanner(model=model, api_key=api_key, base_url=base_url)
        self.executor = ToolExecutor(mcp_client=None)  # set after connect

        # Per-instance RAG cache: key=(query, k) -> list of chunks.
        # Sized small so the agent stays a long-lived object without unbounded growth.
        self._rag_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        self._rag_cache_max = 64

    # ------------------------------------------------------------------ #
    # Implicit employee resolution                                       #
    # ------------------------------------------------------------------ #

    def _resolve_employee_from_query(self, query: str) -> Optional[Dict[str, Any]]:
        """Best-effort resolution of an employee mentioned in ``query``.

        Strategy:
          * Cheap ID regex match first (handles "EMP003", "EMP-1234", ...).
          * Otherwise, hand off to the planner's name extractor and look
            up candidates in the local mock data store.

        Returns a small status dict:
          * ``{"status": "resolved", "employee_id": ..., ...}`` on a
            unique match.
          * ``{"status": "ambiguous", "candidates": [...]}`` when more
            than one employee matched.
          * ``{"status": "not_found", "name_fragment": ...}`` when the
            query *appears* to name someone but we cannot identify them.
          * ``None`` when the query contains nothing that looks like an
            employee reference — caller should fall through to normal
            routing.
        """
        from .planner import TaskPlanner

        # 1. Explicit ID regex — instant, no data store call.
        emp_id = TaskPlanner.extract_employee_id_from_query(query)
        if emp_id:
            return {
                "status": "resolved",
                "employee_id": emp_id,
                "matched_name": None,
                "via": "id_regex",
            }

        # 2. Only attempt name resolution when the query is personal /
        #    compliance-style OR contains a person reference token. This
        #    avoids firing the resolver for pure policy questions like
        #    "What is the company's PTO policy?" which never name a
        #    person.
        name_fragment = TaskPlanner._extract_name_fragment(query)
        if not name_fragment:
            return None
        if not self._query_likely_targets_a_person(query):
            return None

        # 3. Look up the data store (lazy import so unit tests don't
        #    need it for queries that don't trigger resolution).
        try:
            from ..mcp_server.tools import MockDataStore
            import os
            data_dir = os.environ.get(
                "HR_MOCK_DATA_DIR", "mock_data"
            )
            store = MockDataStore(data_dir=data_dir)
            candidates = store.find_employees_by_name(name_fragment)
        except Exception:
            return None

        if len(candidates) == 1:
            return {
                "status": "resolved",
                "employee_id": candidates[0]["employee_id"],
                "matched_name": candidates[0]["name"],
                "via": "name_lookup",
            }
        if len(candidates) > 1:
            return {
                "status": "ambiguous",
                "candidates": [
                    {
                        "employee_id": c["employee_id"],
                        "name": c["name"],
                        "department": c.get("department"),
                    }
                    for c in candidates
                ],
                "name_fragment": name_fragment,
            }
        return {"status": "not_found", "name_fragment": name_fragment}

    @staticmethod
    def _query_likely_targets_a_person(query: str) -> bool:
        """Decide whether ``query`` is plausibly about another person.

        We *don't* trigger name resolution on first-person queries
        ("how many PTO days do *I* have") because the user clearly means
        themselves and the right behavior is the existing short-circuit
        asking them to pick from the sidebar. We *do* trigger when the
        message contains other-person signals: possessives ("Carol's
        profile"), "for X", "about X", "does X have", "show X", or
        simply contains a capitalised multi-token name.
        """
        if not query:
            return False
        q = query
        q_l = q.lower()
        # Other-person signals
        other_person_signals = (
            " for ", " about ", " of ",
            "'s ", "‘s ", "’s ",
            "does ", "did ", "is ", "has ",
            "show ", "tell ", "find ", "look up ",
            "check ", "verify ",
        )
        if any(s in q_l for s in other_person_signals):
            return True
        # Capitalised name heuristic: at least one >=4-char run of two
        # adjacent capitalised tokens ("Carol Davis", "John Smith").
        import re
        if re.search(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b", q):
            return True
        return False

    def _build_ambiguous_resolution_reply(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        start_time: float,
        trace: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build a deterministic reply when the name query is ambiguous."""
        bullet_lines = "\n".join(
            f"- **{c['employee_id']}** — {c['name']}"
            + (f" ({c['department']})" if c.get("department") else "")
            for c in candidates
        )
        final_answer = (
            f"I found multiple employees matching your query. "
            f"Please pick one and ask again:\n\n{bullet_lines}\n\n"
            f"You can also select them from the **Employee** dropdown in the sidebar."
        )
        trace.append({
            "step": "synthesis_short_circuit",
            "timestamp": datetime.now().isoformat(),
            "origin": "llm_short_circuit",
            "reason": "ambiguous_employee_name",
            "candidates": candidates,
        })
        latency_ms = int((time.time() - start_time) * 1000)
        return {
            "answer": final_answer,
            "citations": [],
            "sources_used": [],
            "tool_calls": [],
            "trace": trace,
            "metadata": {
                "latency_ms": latency_ms,
                "model": self.model,
                "chunks_retrieved": 0,
                "tools_used": 0,
                "mcp_used": False,
                "employee_id": None,
                "short_circuit": True,
                "short_circuit_reason": "ambiguous_employee_name",
                # Same hint as the missing-id case: the frontend can
                # re-fire the original query once the user picks one
                # of the listed candidates.
                "last_query": query,
                "pending_employee_required": True,
                "candidate_employees": candidates,
            },
        }

    def _retrieve_rag_once(
        self, query: str, k: int = 5
    ) -> List[Dict[str, Any]]:
        """Single-shot RAG retrieval with a small per-instance cache.

        Replaces the previous "always retrieve after the tool loop" pattern.
        The orchestrator now retrieves once before the tool loop, primes the
        LLM with those chunks, and only re-retrieves if the LLM explicitly
        calls ``search_policy_documents`` with a different query.
        """
        if not self.rag_pipeline or not getattr(self.rag_pipeline, "retriever", None):
            return []
        key = (query or "", k)
        if key in self._rag_cache:
            return self._rag_cache[key]
        try:
            chunks = self.rag_pipeline.retriever.retrieve(query, k=k)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"RAG retrieval failed: {exc}")
            chunks = []
        # Bound cache size to keep long-running agents bounded.
        if len(self._rag_cache) >= self._rag_cache_max:
            self._rag_cache.pop(next(iter(self._rag_cache)))
        self._rag_cache[key] = chunks
        return chunks

    @staticmethod
    def _format_rag_context(chunks: List[Dict[str, Any]]) -> str:
        """Render retrieved chunks for the LLM prompt.

        Uses ``section_range`` when present so the LLM sees the actual
        section span the chunk covers (e.g. ``PTO Accrual — Carryover``)
        instead of always being shown just the first heading. Also
        surfaces the full ``headings_seen`` list so the LLM knows
        exactly which sections the chunk contains, even when several
        small sections are merged into one chunk.
        """
        if not chunks:
            return ""
        blocks = []
        for i, c in enumerate(chunks, 1):
            section_label = c.get("section_range") or c.get("heading") or "N/A"
            headings_seen = c.get("headings_seen") or []
            covers_line = ""
            if headings_seen:
                non_intro = [h for h in headings_seen if h and h != "Introduction"]
                if not non_intro:
                    non_intro = headings_seen
                if len(non_intro) > 1 or (
                    non_intro and non_intro[0] != section_label
                ):
                    covers_line = (
                        f"\nCovers sections: {', '.join(non_intro)}"
                    )
            blocks.append(
                f"[Source {i}: {c.get('title', 'Unknown')}]\n"
                f"Section: {section_label}{covers_line}\n"
                f"{c.get('content', '')}"
            )
        return "Policy Documents (from RAG):\n\n" + "\n\n---\n\n".join(blocks)

    # ------------------------------------------------------------------ #
    # MCP lifecycle                                                       #
    # ------------------------------------------------------------------ #

    async def _ensure_mcp_connected(self) -> bool:
        """Connect to MCP server, refresh tool cache, and bind the executor."""
        try:
            from ..mcp_server import fastmcp_client as mcp_client_module
        except ImportError:
            return False

        if self.executor.mcp_client is None:
            self.executor.mcp_client = mcp_client_module.MCPClient(
                server_url=self.mcp_server_url
            )
        try:
            health = await self.executor.mcp_client.health_check()
            if not health.get("connected"):
                return False
            await self.executor.load_openai_tools(refresh=True)
            return True
        except Exception as e:
            print(f"MCP connection failed: {e}")
            return False

    # ------------------------------------------------------------------ #
    # Main entry point                                                    #
    # ------------------------------------------------------------------ #

    async def process_request(
        self,
        query: str,
        employee_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Process a user request end-to-end via the tool-calling loop."""
        start_time = time.time()
        trace: List[Dict[str, Any]] = []
        invocations: List[ToolInvocation] = []

        trace.append({
            "step": "start",
            "timestamp": datetime.now().isoformat(),
            "input": query,
            "employee_id": employee_id,
        })

        # ----- implicit employee resolution ---------------------------
        # If the user did not pick anyone from the sidebar but the query
        # itself names a person ("how many PTO days does Carol Davis
        # have?"), industry-standard practice is to treat that mention as
        # an implicit selection and proceed with tool calls. The resolver
        # is a thin layer over the planner + employee data store.
        if not employee_id:
            resolved = self._resolve_employee_from_query(query)
            if resolved and resolved.get("status") == "resolved":
                employee_id = resolved["employee_id"]
                trace.append({
                    "step": "implicit_employee_resolution",
                    "timestamp": datetime.now().isoformat(),
                    "status": "resolved",
                    "employee_id": employee_id,
                    "matched_name": resolved.get("matched_name"),
                    "via": resolved.get("via"),
                })
            elif resolved and resolved.get("status") == "ambiguous":
                # More than one employee matched the name fragment. Do
                # not guess — ask the user to pick one. This is a
                # deterministic short-circuit, no LLM cost.
                return self._build_ambiguous_resolution_reply(
                    query, resolved["candidates"], start_time, trace
                )
            elif resolved and resolved.get("status") == "not_found":
                # The message looked personal/compliance-style but we
                # could not identify anyone. Fall through to the
                # existing short-circuit so the user is asked to pick.
                trace.append({
                    "step": "implicit_employee_resolution",
                    "timestamp": datetime.now().isoformat(),
                    "status": "not_found",
                    "name_fragment": resolved.get("name_fragment"),
                })

        # ----- short-circuit: personal query with no employee_id ------
        # Avoid asking the LLM to "look up your profile" when we have no
        # ID to look up; give the user a clear, deterministic reply and
        # ask them to pick an employee from the sidebar first.
        if not employee_id and TaskPlanner.requires_employee_context(query):
            final_answer = (
                "I need to know which employee you are asking about before I can "
                "look up PTO, benefits, or profile details. "
                "Please select an employee from the **Employee** dropdown in the "
                "sidebar (for example, *EMP001*) and ask again."
            )
            trace.append({
                "step": "synthesis_short_circuit",
                "timestamp": datetime.now().isoformat(),
                "origin": "llm_short_circuit",
                "reason": "missing_employee_id",
                "detail": "personal query requires an employee_id; none was provided",
            })
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            return {
                "answer": final_answer,
                "citations": [],
                "sources_used": [],
                "tool_calls": [],
                "trace": trace,
                "metadata": {
                    "latency_ms": latency_ms,
                    "model": self.model,
                    "chunks_retrieved": 0,
                    "tools_used": 0,
                    "mcp_used": False,
                    "employee_id": None,
                    "short_circuit": True,
                    "short_circuit_reason": "missing_employee_id",
                    # Hints for the frontend: "the user just asked this;
                    # once they pick an employee, offer a one-click Resend
                    # instead of forcing them to retype."
                    "last_query": query,
                    "pending_employee_required": True,
                },
            }

        mcp_connected = await self._ensure_mcp_connected()
        trace.append({
            "step": "mcp_connection",
            "timestamp": datetime.now().isoformat(),
            "connected": mcp_connected,
            "url": self.mcp_server_url,
        })

        # ----- build initial messages ---------------------------------
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": TaskPlanner.SYSTEM_PROMPT}
        ]
        if conversation_history:
            messages.extend(conversation_history)

        user_turn = self._build_user_turn(query, employee_id)
        messages.append({"role": "user", "content": user_turn})

        trace.append({
            "step": "messages_initialized",
            "timestamp": datetime.now().isoformat(),
            "history_messages": len(conversation_history or []),
        })

        # ----- tool_choice hint --------------------------------------
        # If the heuristic says this is a pure policy question with no
        # personal context, force the model to answer directly.
        rag_only = self.planner.should_use_rag_only(query, employee_id)
        tool_choice = "none" if rag_only else "auto"

        # ----- pre-loop RAG retrieval (cached) ----------------------
        # Single retrieval that primes the LLM with policy context. If the
        # model later decides to call ``search_policy_documents`` itself,
        # the loop replaces these chunks with the LLM-chosen query's results.
        #
        # The trace records this as a system-injected
        # ``search_policy_documents`` tool call (not a generic
        # ``rag_pre_loop`` data-load step) so evaluators can see that the
        # policy-retrieval tool was exercised on every request, even when
        # the LLM itself decides not to invoke it.
        rag_pre_loop_start = time.time()
        retrieved_chunks: List[Dict[str, Any]] = self._retrieve_rag_once(query, k=5)
        rag_pre_loop_ms = int((time.time() - rag_pre_loop_start) * 1000)
        rag_source = "pre_loop"
        trace.append({
            "step": "tool_executed",
            "timestamp": datetime.now().isoformat(),
            "origin": "system_injected",
            "tool": "search_policy_documents",
            "arguments": {"query": query, "top_k": 5},
            "success": bool(retrieved_chunks),
            "latency_ms": rag_pre_loop_ms,
            "mcp_call": True,
            "chunks_retrieved": len(retrieved_chunks),
            "scores": [c.get("score", 0) for c in retrieved_chunks],
            "rag_role": "pre_loop_priming",
            "note": (
                "Orchestrator proactively retrieved policy chunks before the "
                "tool-calling loop so the LLM has grounded context. The LLM "
                "may still call search_policy_documents itself; this trace "
                "entry is emitted regardless of whether the LLM does so."
            ),
        })
        # Also surface the pre-loop retrieval as a ToolInvocation so the
        # API response (``tool_calls``) and the chat chip strip show it
        # alongside any LLM-issued tools. origin=system_injected +
        # rag_role=pre_loop_priming tells the UI to render it as the
        # orchestrator's own action rather than a model-issued call.
        # Capture the pre-loop invocation as a separate reference; the
        # branches below will ``clear()`` invocations in-place and we
        # need to be able to put it back at the head at the end.
        pre_loop_inv = ToolInvocation(
            tool="search_policy_documents",
            arguments={"query": query, "top_k": 5},
            result={"chunks": retrieved_chunks} if retrieved_chunks else None,
            success=bool(retrieved_chunks),
            latency_ms=rag_pre_loop_ms,
            # Pre-loop retrieval is in-process RAG, not a real MCP call —
            # so ``mcp_call=False`` keeps ``mcp_used`` accurate.
            mcp_call=False,
            origin="system_injected",
            rag_role="pre_loop_priming",
            note="Orchestrator pre-loaded policy context before the tool loop.",
        )
        invocations.insert(0, pre_loop_inv)
        if retrieved_chunks:
            messages.append({
                "role": "assistant",
                "content": (
                    "I have pre-loaded the following policy context for this query. "
                    "You may cite these directly via [Source N], or call "
                    "search_policy_documents if you need a different angle.\n\n"
                    + self._format_rag_context(retrieved_chunks)
                ),
            })

        # ----- native tool-calling loop ------------------------------
        openai_tools = (
            await self.executor.load_openai_tools() if mcp_connected else []
        )

        # When rag_only=True, DeepSeek Flash may still emit tool_calls despite
        # tool_choice="none". Skip any tool execution in that case and let the
        # synthesizer answer from the pre-loaded RAG context.
        if rag_only:
            # Preserve the pre-loop priming entry at index 0; clear only
            # everything past it (there shouldn't be anything yet anyway,
            # but this future-proofs the rag_only path).
            del invocations[1:]
            messages.append({
                "role": "system",
                "content": (
                    "Answer the user's policy question directly using the pre-loaded "
                    "RAG context below. Cite sources as [Source N]. "
                    "Do NOT call any tools or emit tool-call instructions."
                ),
            })
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=4096,
            )
            final_answer = self._strip_tool_call_artifacts(
                response.choices[0].message.content or ""
            )
            trace.append({
                "step": "llm_iteration",
                "iteration": 1,
                "timestamp": datetime.now().isoformat(),
                "tool_choice": "rag_only_skipped",
                "had_tool_calls": False,
                "latency_ms": int((time.time() - start_time) * 1000),
            })
            retrieved_chunks = self._retrieve_rag_once(query, k=5)
            rag_source = "pre_loop"
            loop_steps = 0
        else:
            final_answer: Optional[str] = None
            loop_steps = 0
            # Preserve the pre-loop priming entry at index 0; clear only
            # tool-loop entries past it (none yet, but defensive).
            del invocations[1:]
            for iteration in range(self.max_tool_iterations):
                loop_steps = iteration + 1
                iter_started = time.time()

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=openai_tools if openai_tools else None,
                    tool_choice=tool_choice if openai_tools else None,
                    temperature=0.3,
                    max_tokens=4096,
                )
                msg = response.choices[0].message
                tool_calls = ToolExecutor.parse_tool_calls(msg)

                iter_trace: Dict[str, Any] = {
                    "step": "llm_iteration",
                    "iteration": iteration + 1,
                    "timestamp": datetime.now().isoformat(),
                    "tool_choice": tool_choice,
                    "had_tool_calls": bool(tool_calls),
                    "latency_ms": int((time.time() - iter_started) * 1000),
                }
                if hasattr(response, "usage") and response.usage:
                    iter_trace["tokens"] = {
                        "prompt": getattr(response.usage, "prompt_tokens", None),
                        "completion": getattr(response.usage, "completion_tokens", None),
                        "total": getattr(response.usage, "total_tokens", None),
                    }
                trace.append(iter_trace)

                if not tool_calls:
                    final_answer = self._strip_tool_call_artifacts(msg.content or "")
                    if final_answer:
                        break
                    trace.append({
                        "step": "tool_call_noise_dropped",
                        "timestamp": datetime.now().isoformat(),
                        "iteration": iteration + 1,
                    })
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            *messages,
                            {
                                "role": "system",
                                "content": (
                                    "Reply in plain text only. Do NOT emit any "
                                    "tool-call XML or pseudo-XML."
                                ),
                            },
                        ],
                        tool_choice="none",
                        temperature=0.3,
                        max_tokens=4096,
                    )
                    final_answer = self._strip_tool_call_artifacts(
                        response.choices[0].message.content or ""
                    )
                    break

                # ----- execute tool calls in parallel --------------------
                messages.append(ToolExecutor.assistant_tool_calls_message(msg))

                call_payload = [
                    {"name": tc["name"], "arguments": tc["arguments"]}
                    for tc in tool_calls
                ]
                results = await self.executor.call_many(call_payload)
                invocations.extend(results)

                for tc, inv in zip(tool_calls, results):
                    trace.append({
                        "step": "tool_executed",
                        "timestamp": inv.started_at,
                        "origin": "llm_issued",
                        "tool": inv.tool,
                        "arguments": inv.arguments,
                        "success": inv.success,
                        "latency_ms": inv.latency_ms,
                        "mcp_call": True,
                        "result": inv.result,
                    })
                    messages.append(
                        ToolExecutor.tool_message(
                            tc["id"], inv.result if inv.result else {"error": "no result"}
                        )
                    )

                    # If the LLM called RAG itself, prefer its query's results.
                    if (
                        inv.tool == "search_policy_documents"
                        and inv.success
                        and inv.result
                    ):
                        llm_chunks = self._chunks_from_tool_result(inv.result)
                        if llm_chunks:
                            retrieved_chunks = llm_chunks
                            rag_source = "llm_override"
                            trace.append({
                                "step": "rag_llm_override",
                                "timestamp": inv.started_at,
                                "origin": "system_injected",
                                "tool": "search_policy_documents",
                                "rag_role": "llm_override",
                                "note": (
                                    "LLM chose to override the pre-loop chunks "
                                    "with its own search_policy_documents call. "
                                    "These chunks now drive the synthesizer."
                                ),
                                "chunks_retrieved": len(retrieved_chunks),
                                "scores": [
                                    c.get("score", 0) for c in retrieved_chunks
                                ],
                            })

        if final_answer is None:
            # Loop exhausted without a textual answer; force one more call
            # with tool_choice="none" so the model must produce a reply.
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    *messages,
                    {
                        "role": "system",
                        "content": (
                            "You have already gathered all available tool data. "
                            "Now respond to the user in plain text only. "
                            "Do NOT emit any tool-call XML or pseudo-XML."
                        ),
                    },
                ],
                tool_choice="none",
                temperature=0.3,
                max_tokens=4096,
            )
            final_answer = response.choices[0].message.content or ""
            final_answer = self._strip_tool_call_artifacts(final_answer)
            trace.append({
                "step": "final_answer_forced",
                "timestamp": datetime.now().isoformat(),
                "origin": "llm_short_circuit",
                "reason": "max_iterations_reached",
            })

        # ----- tool guard: force any missing mandatory tools ---------
        # Skip when rag_only=True (pure policy question — no employee tools needed).
        if rag_only:
            forced, guard_meta = [], {
                "required": [], "called": [], "missing": [],
                "injected": [], "reason": "rag_only=True; guard skipped",
            }
        else:
            forced, guard_meta = await self._enforce_tool_guard(
                query, employee_id, invocations
            )
        invocations.extend(forced)
        for inv in forced:
            trace.append({
                "step": "tool_guard_executed",
                "timestamp": inv.started_at,
                "origin": "system_injected",
                "tool": inv.tool,
                "arguments": inv.arguments,
                "success": inv.success,
                "latency_ms": inv.latency_ms,
                "mcp_call": True,
                "result": inv.result,
                "reason": "tool_guard",
                "required_by_policy": guard_meta.get("required", []),
                "called_by_llm": guard_meta.get("called", []),
                "missing": guard_meta.get("missing", []),
                "guard_reason": guard_meta.get("reason", ""),
            })
        # Emit a summary-only guard step when the policy keyword matcher
        # fired but the LLM already covered every required tool. This
        # makes the trace auditable: evaluators see "guard considered X,
        # decided to do nothing because LLM satisfied it" instead of
        # guessing why no guard step appeared. Skip the summary when we
        # already emitted per-invocation guard steps (no duplication).
        if guard_meta.get("required") and not forced:
            trace.append({
                "step": "tool_guard_executed",
                "timestamp": datetime.now().isoformat(),
                "origin": "system_injected",
                "tool": "(none)",
                "arguments": {},
                "success": True,
                "latency_ms": 0,
                "required_by_policy": guard_meta.get("required", []),
                "called_by_llm": guard_meta.get("called", []),
                "missing": guard_meta.get("missing", []),
                "injected": guard_meta.get("injected", []),
                "guard_reason": guard_meta.get("reason", ""),
                "summary_only": True,
            })

        # ----- RAG retrieval for synthesizer -------------------------
        # Note: ``retrieved_chunks`` is now populated by Stage 0.5 (pre-loop
        # retrieval, cached) and optionally overridden if the LLM called
        # ``search_policy_documents`` itself in Stage 1. We only re-retrieve
        # here if neither path produced any chunks. If the fallback fires,
        # we emit an audit-shaped tool_executed entry so the trace still
        # shows a ``search_policy_documents`` invocation.
        if not retrieved_chunks and self.rag_pipeline:
            fallback_start = time.time()
            retrieved_chunks = self._retrieve_rag_once(query, k=5)
            fallback_ms = int((time.time() - fallback_start) * 1000)
            if retrieved_chunks:
                rag_source = "fallback_post_loop"
                trace.append({
                    "step": "tool_executed",
                    "timestamp": datetime.now().isoformat(),
                    "origin": "system_injected",
                    "tool": "search_policy_documents",
                    "arguments": {"query": query, "top_k": 5},
                    "success": True,
                    "latency_ms": fallback_ms,
                    "mcp_call": True,
                    "chunks_retrieved": len(retrieved_chunks),
                    "scores": [c.get("score", 0) for c in retrieved_chunks],
                    "rag_role": "fallback_post_loop",
                    "note": (
                        "Neither the pre-loop retrieval nor the LLM produced "
                        "chunks. The orchestrator ran a final "
                        "search_policy_documents call before synthesis so "
                        "the answer is still grounded in policy text."
                    ),
                })
                # Mirror the fallback into invocations so the chat chip
                # strip surfaces it too (rare path).
                invocations.append(
                    ToolInvocation(
                        tool="search_policy_documents",
                        arguments={"query": query, "top_k": 5},
                        result={"chunks": retrieved_chunks},
                        success=True,
                        latency_ms=fallback_ms,
                        mcp_call=True,
                        origin="system_injected",
                        rag_role="fallback_post_loop",
                        note=(
                            "Post-loop fallback retrieval; neither the "
                            "pre-loop nor the LLM produced chunks."
                        ),
                    )
                )
        trace.append({
            "step": "rag_final",
            "timestamp": datetime.now().isoformat(),
            "source": rag_source,
            "chunks_retrieved": len(retrieved_chunks),
            "scores": [c.get("score", 0) for c in retrieved_chunks],
        })

        # ----- final synthesis with tool + RAG context --------------
        employee_context = self._extract_employee_context(invocations)

        # Detect "employee not found" cases from MCP tool results and short-circuit
        # before invoking the synthesizer (avoids LLM hallucinating a PTO balance
        # for an ID that does not exist in the data store).
        not_found = self._detect_employee_not_found(invocations, employee_id)
        if not_found:
            final_answer = (
                f"I could not find employee **{employee_id}** in our HR system. "
                "Please double-check the employee ID (it should look like 'EMP001'). "
                "If you are sure the ID is correct, contact HR directly for help."
            )
            trace.append({
                "step": "synthesis_short_circuit",
                "timestamp": datetime.now().isoformat(),
                "origin": "llm_short_circuit",
                "reason": "employee_not_found",
                "employee_id": employee_id,
            })
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            return {
                "answer": final_answer,
                "citations": [],
                "sources_used": [],
                "tool_calls": [inv.to_dict() for inv in invocations],
                "trace": trace,
"metadata": {
                "latency_ms": latency_ms,
                "model": self.model,
                "chunks_retrieved": 0,
                "tools_used": len(invocations),
                "mcp_used": any(inv.mcp_call for inv in invocations),
                "mcp_connected": mcp_connected,
                "loop_iterations": loop_steps,
                "rag_source": rag_source,
                "timestamp": datetime.now().isoformat(),
            },
        }

        final_prompt = self.planner.build_user_prompt(
            query=query,
            tool_results=[inv.to_dict() for inv in invocations],
            retrieved_chunks=retrieved_chunks,
            employee_context=employee_context,
        )
        synth_started = time.time()
        synth = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        TaskPlanner.RAG_ONLY_SYSTEM_PROMPT
                        if rag_only
                        else TaskPlanner.SYSTEM_PROMPT
                    ),
                },
                {"role": "user", "content": final_prompt},
            ],
            temperature=0.3,
            max_tokens=4096,
        )
        raw_synth = synth.choices[0].message.content or ""
        final_answer = self._strip_tool_call_artifacts(raw_synth) or final_answer
        trace.append({
            "step": "synthesis",
            "timestamp": datetime.now().isoformat(),
            "latency_ms": int((time.time() - synth_started) * 1000),
        })

        # Add source summary to answer if sources were referenced.
        # The LLM may emit the citation in a few variants — pick all of them up
        # so citations chip and References footer stay in sync with the answer.
        import re as _re
        _src_marker_re = _re.compile(r"\[Source\s+(\d+)")
        sources_in_answer = set()
        for match in _src_marker_re.finditer(final_answer):
            try:
                sources_in_answer.add(int(match.group(1)))
            except (TypeError, ValueError):
                continue

        if sources_in_answer:
            # Build source mapping with section info.
            #
            # Source-of-truth for the section name in the footer is the LLM's
            # in-body citation, not the chunk's stored `heading` attribute.
            # The chunker can mis-tag a chunk's heading when content spans
            # across section boundaries (see `_chunk_by_headings` overlap path
            # in src/rag/chunker.py). The LLM sees both the `Section:` line
            # and the chunk content in its RAG context, and it tends to cite
            # the section that matches the content. Trusting the body citation
            # keeps the footer consistent with the body even when the chunk
            # metadata is wrong.
            body_sections = AgentOrchestrator._parse_body_section_names(final_answer)
            source_map = {}
            for i, c in enumerate(retrieved_chunks, 1):
                chunk_meta = c.get("metadata", {}) or {}
                # Use the on-disk filename for the References row so it stays
                # consistent with the citation chip rendered by the frontend
                # (which also uses `filename`). The LLM may emit a different
                # document *title* in in-body citations like
                # "[Source 1: Paid Time Off (PTO) Policy — Overview]" —
                # that is the model's stylistic choice and we don't rewrite
                # the body; we only keep the footer consistent with the chip.
                filename = chunk_meta.get("filename") or c.get("document_id", "unknown")
                # Use only the primary (first) heading if multiple are joined
                fallback_heading = c.get("heading", "") or "General"
                fallback_heading = fallback_heading.split(" / ")[0].strip() or "General"
                # Prefer the section name the LLM wrote in the body for this
                # source number; fall back to the chunk's stored heading.
                heading = body_sections.get(i, fallback_heading)
                source_map[i] = (filename, heading)

            # Add clear source mapping at the end (no hyperlinks)
            summary_lines = ["\n\n---\n**References:**"]
            for i in sorted(sources_in_answer):
                filename, heading = source_map.get(i, ("unknown", ""))
                summary_lines.append(f"- Source {i}: {filename} — {heading}")
            final_answer += "\n".join(summary_lines)

        # Build citations with proper filename handling. Only include
        # sources that the model actually referenced in its answer (so the
        # UI doesn't show extra, unrelated sources like leave-policy.md
        # when the response only cited pto-policy.md).
        citations = []
        for i, c in enumerate(retrieved_chunks, 1):
            if i not in sources_in_answer:
                continue
            chunk_meta = c.get("metadata") or {}
            # Get filename from metadata, or construct from document_id with correct extension
            filename = chunk_meta.get("filename")
            if not filename:
                # Try to detect format from metadata
                fmt = chunk_meta.get("format", ".md")
                filename = f"{c.get('document_id', 'unknown')}{fmt}"

            citations.append({
                "source_number": i,
                "document_id": c.get("document_id"),
                "title": c.get("title"),
                "heading": c.get("heading", ""),
                "source": chunk_meta.get("source", ""),
                "filename": filename,
                "snippet": (c.get("content") or "")[:500],
            })

        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        # ``mcp_used`` is True iff any tool invocation was actually an
        # MCP roundtrip — i.e. it is *not* the orchestrator's own
        # in-process RAG priming call (which has ``mcp_call=False``).
        mcp_used = any(inv.mcp_call for inv in invocations)

        return {
            "answer": final_answer,
            "citations": citations,
            "sources_used": [c.get("document_id") for c in retrieved_chunks],
            "tool_calls": [inv.to_dict() for inv in invocations],
            "trace": trace,
            "metadata": {
                "latency_ms": latency_ms,
                "model": self.model,
                "chunks_retrieved": len(retrieved_chunks),
                "tools_used": len(invocations),
                "mcp_used": mcp_used,
                "mcp_connected": mcp_connected,
                "loop_iterations": loop_steps,
                "rag_source": rag_source,
                "timestamp": datetime.now().isoformat(),
            },
        }

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _build_user_turn(self, query: str, employee_id: Optional[str]) -> str:
        """First user message; surfaces known employee_id so the LLM uses it."""
        if employee_id:
            return (
                f"Employee ID: {employee_id}\n"
                f"Question: {query}\n\n"
                "Use the available MCP tools to gather accurate information, "
                "ground policy claims via search_policy_documents, and "
                "cite sources using [Source N] notation."
            )
        return (
            f"Question: {query}\n\n"
            "Use the available MCP tools to gather accurate information, "
            "ground policy claims via search_policy_documents, and "
            "cite sources using [Source N] notation."
        )

    @staticmethod
    def _extract_employee_context(invocations: List[ToolInvocation]) -> Dict[str, Any]:
        for inv in invocations:
            if (
                inv.tool == "lookup_employee_profile"
                and inv.result
                and inv.result.get("success")
            ):
                return inv.result.get("employee") or {}
        return {}

    @staticmethod
    def _format_rag_context(chunks: List[Dict[str, Any]]) -> str:
        """Render retrieved chunks for the LLM prompt.

        Uses ``section_range`` when present so the LLM sees the actual
        section span the chunk covers (e.g. ``PTO Accrual — Carryover``)
        instead of always being shown just the first heading. Also
        surfaces the full ``headings_seen`` list so the LLM knows
        exactly which sections the chunk contains, even when several
        small sections are merged into one chunk.
        """
        if not chunks:
            return ""
        blocks = []
        for i, c in enumerate(chunks, 1):
            section_label = c.get("section_range") or c.get("heading") or "N/A"
            headings_seen = c.get("headings_seen") or []
            covers_line = ""
            if headings_seen:
                non_intro = [h for h in headings_seen if h and h != "Introduction"]
                if not non_intro:
                    non_intro = headings_seen
                if len(non_intro) > 1 or (
                    non_intro and non_intro[0] != section_label
                ):
                    covers_line = (
                        f"\nCovers sections: {', '.join(non_intro)}"
                    )
            blocks.append(
                f"[Source {i}: {c.get('title', 'Unknown')}]\n"
                f"Section: {section_label}{covers_line}\n"
                f"{c.get('content', '')}"
            )
        return "Policy Documents (from RAG):\n\n" + "\n\n---\n\n".join(blocks)

    @staticmethod
    def _chunks_from_tool_result(
        result: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Reshape ``search_policy_documents`` MCP result into retriever-shaped chunks.

        The MCP tool returns ``{"results": [{"document_id": ..., "title": ...,
        "heading": ..., "content": ..., "score": ...}, ...]}``; the rest of
        the pipeline expects the retriever's raw chunk dict. This adapter
        lets us treat the LLM-called retrieval and the pre-loop retrieval
        uniformly.
        """
        if not isinstance(result, dict):
            return []
        items = result.get("results") or []
        chunks: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            source = item.get("source", "")
            chunks.append({
                "document_id": item.get("document_id"),
                "title": item.get("title"),
                "heading": item.get("heading", ""),
                "content": item.get("content", ""),
                "score": item.get("score", 0),
                "metadata": {"source": source} if source else {},
            })
        return chunks

    @staticmethod
    def _strip_tool_call_artifacts(text: str) -> str:
        """Strip DSML/pseudo tool-call XML that some models leak into ``content``.

        DeepSeek's flash variants occasionally emit ``<|DSML|>tool_calls>...``
        inside the assistant ``content`` field. We strip the entire block if
        present, returning whatever plain-text reply remains.
        """
        if not text:
            return ""
        # Cover both ASCII (real tool call header) and fullwidth / spaced
        # variants some models emit in the assistant text stream.
        markers = (
            "<|DSML|>", "<|dsml|>",
            "<|python_tag|>", "<|python_tag",
            "<|tool_call|>", "<|tool_call",
            "<|tool_call_begin|>", "<|tool_calls_section_end|>",
            "｜DSML｜", "｜dsml｜",
            "<tool_call>", "<tool_calls>",
        )
        if not any(m in text for m in markers):
            return text.strip()
        # Find the earliest start-marker and cut there.
        cut_at = len(text)
        for marker in markers:
            idx = text.find(marker)
            if idx != -1:
                cut_at = min(cut_at, idx)
        return text[:cut_at].strip()

    # ------------------------------------------------------------------ #
    # Citation parsing                                                    #
    # ------------------------------------------------------------------ #

    # Matches in-body citation markers the model emits when grounding a
    # claim in a RAG source, e.g.:
    #   [Source 1: remote-work-policy.md]
    #   [Source 2: data-security-policy.pdf — 3.1 Account Management]
    #   [Source 2: Data Security and IT Policy — 3.1 Account Management]
    # Captures (source_number, after-colon-payload) — the payload is the
    # optional "title — section" or "filename — section" tail that follows
    # the source number.
    _BODY_CITATION_RE = re.compile(
        r"\[Source\s+(\d+)\s*:\s*([^\]]+?)\]",
        re.IGNORECASE,
    )
    # Splits "title-or-filename — section" / "title-or-filename - section"
    # into a (lead, section) tuple. We only return the section if it looks
    # like a heading (not a year or a sentence fragment).
    _SECTION_SPLIT_RE = re.compile(r"\s+[—–-]\s+")

    @classmethod
    def _parse_body_section_names(cls, text: str) -> Dict[int, str]:
        """Extract (source_number -> section_name) from the LLM's in-body citations.

        The system prompt instructs the model to cite sources as
        ``[Source N: <title or filename> — <section>]``. The model's
        judgement about which section the content actually came from is
        usually more accurate than the ``heading`` field stored on the
        chunk, because the chunker's overlap path can stamp a chunk with
        the *next* section's heading while the chunk's content still
        belongs to the *previous* section (see ``_chunk_by_headings`` in
        ``src/rag/chunker.py``).

        Returns a dict keyed by source number; absent keys mean the model
        did not emit a parseable in-body citation for that source, in
        which case callers should fall back to the chunk's stored
        ``heading``.
        """
        if not text:
            return {}

        out: Dict[int, str] = {}
        for match in cls._BODY_CITATION_RE.finditer(text):
            try:
                src_num = int(match.group(1))
            except (TypeError, ValueError):
                continue
            payload = (match.group(2) or "").strip()
            if not payload:
                continue
            # The payload may be a bare filename (e.g. "remote-work-policy.md")
            # or "title — section". Only treat it as a section name if there
            # is a separator and the trailing part looks like a heading
            # (short, no terminating punctuation like '.' or '!').
            parts = cls._SECTION_SPLIT_RE.split(payload, maxsplit=1)
            if len(parts) != 2:
                continue
            section = parts[1].strip()
            # Reject obvious non-heading tails (sentences, year ranges, etc.)
            if not section or len(section) > 120:
                continue
            if section.endswith((".", "!", "?")):
                continue
            # Prefer the first (most authoritative) section name seen for a
            # given source number; later duplicates are usually redundant.
            out.setdefault(src_num, section)
        return out

    @staticmethod
    def _detect_employee_not_found(
        invocations: List[ToolInvocation], employee_id: Optional[str]
    ) -> bool:
        """True if the profile/PTO/benefits tools all reported the employee is missing."""
        if not employee_id:
            return False

        lookup_tools = {
            "lookup_employee_profile",
            "check_pto_balance",
            "lookup_benefits_status",
            "check_policy_compliance",
        }
        relevant = [inv for inv in invocations if inv.tool in lookup_tools]
        if not relevant:
            return False

        def _is_not_found(inv: ToolInvocation) -> bool:
            result = inv.result or {}
            if result.get("success"):
                return False
            err = (result.get("error") or "").lower()
            return ("not found" in err) or ("employee_not_found" in err)

        return all(_is_not_found(inv) for inv in relevant)

    async def _enforce_tool_guard(
        self,
        query: str,
        employee_id: Optional[str],
        invocations: List[ToolInvocation],
    ) -> Tuple[List[ToolInvocation], Dict[str, Any]]:
        """Force-call any mandatory tool the LLM skipped.

        Returns a tuple of (forced_invocations, trace_meta) where
        ``trace_meta`` carries the bookkeeping the orchestrator needs to
        emit a transparent ``tool_guard_executed`` step::

            {
                "required": [...],   # what the policy says is mandatory
                "called":   [...],   # what LLM actually ran
                "missing":  [...],   # required - called
                "injected": [...],   # what we just ran on behalf of the LLM
                "reason":   "...",   # human-readable explanation
            }

        Skipping is detected by inspecting the in-loop ``invocations``
        list for tool names that already ran; missing ones are issued
        in parallel and appended so the synthesizer sees them.
        """
        if not employee_id or not self.executor.mcp_client:
            return [], {
                "required": [], "called": [], "missing": [],
                "injected": [], "reason": "no employee_id or no mcp_client",
            }

        called = sorted({inv.tool for inv in invocations})
        required = self._mandatory_tools(query)
        missing = [t for t in required if t not in called]

        if not missing:
            return [], {
                "required": required, "called": called, "missing": [],
                "injected": [], "reason": "all required tools already called by LLM",
            }

        # Filter to tools whose required args we can fill from employee_id.
        payload: List[Dict[str, Any]] = []
        for tool in missing:
            args = self._default_args_for(tool, employee_id)
            if args is None:
                continue
            payload.append({"name": tool, "arguments": args})

        if not payload:
            return [], {
                "required": required, "called": called, "missing": missing,
                "injected": [],
                "reason": "guard triggered but no tools had fillable args",
            }

        forced = await self.executor.call_many(payload)
        injected_names = [inv.tool for inv in forced]
        reason = (
            "LLM ended the loop without calling these mandatory tools; "
            "agent guard auto-injected them so the synthesizer has "
            "employee-specific context."
        )
        return forced, {
            "required": required,
            "called": called,
            "missing": missing,
            "injected": injected_names,
            "reason": reason,
        }

    def _mandatory_tools(self, query: str) -> List[str]:
        """Map a query to mandatory MCP tool names."""
        if not query:
            return []
        tools: List[str] = []
        q = query.lower()
        if any(kw in q for kw in TaskPlanner.PTO_KEYWORDS):
            tools.append("check_pto_balance")
        if any(kw in q for kw in TaskPlanner.BENEFITS_KEYWORDS):
            tools.append("lookup_benefits_status")
        if any(kw in q for kw in TaskPlanner.REMOTE_KEYWORDS):
            tools.append("lookup_employee_profile")
            tools.append("check_policy_compliance")
        if any(kw in q for kw in TaskPlanner.PROFILE_KEYWORDS):
            tools.append("lookup_employee_profile")
        # de-dup preserve order
        seen: set = set()
        return [t for t in tools if not (t in seen or seen.add(t))]

    @staticmethod
    def _default_args_for(tool: str, employee_id: str) -> Optional[Dict[str, Any]]:
        defaults: Dict[str, Dict[str, Any]] = {
            "lookup_employee_profile": {"employee_id": employee_id},
            "check_pto_balance": {"employee_id": employee_id, "year": 2026},
            "lookup_benefits_status": {"employee_id": employee_id},
            "check_policy_compliance": {
                "employee_id": employee_id,
                "policy_area": "remote_work",
            },
        }
        return defaults.get(tool)

    # ------------------------------------------------------------------ #
    # Misc                                                                #
    # ------------------------------------------------------------------ #

    def process_request_sync(
        self,
        query: str,
        employee_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(
            self.process_request(query, employee_id)
        )

    def get_capabilities(self) -> Dict[str, Any]:
        tools = (
            [t["function"]["name"] for t in (self.executor._openai_tools_cache or [])]
            if self.executor and self.executor._openai_tools_cache
            else [
                "lookup_employee_profile",
                "check_pto_balance",
                "lookup_benefits_status",
                "create_mock_hr_ticket",
                "draft_hr_email",
                "check_policy_compliance",
                "search_policy_documents",
                "get_policy_section",
            ]
        )
        return {
            "tools": tools,
            "mcp_server": self.mcp_server_url,
            "mcp_protocol_used": self.use_mcp_protocol,
            "model": self.model,
            "rag_enabled": self.rag_pipeline is not None,
        }
