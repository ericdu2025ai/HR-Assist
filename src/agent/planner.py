"""Task planner: builds the prompt and decides intent hints for the agent loop.

The planner no longer drives tool selection directly - that has moved
to the LLM via native tool calling (``executor.py``). What stays here:

* a system prompt that describes the LLM's role and HR-domain rules;
* an intent hint (``should_use_rag_only``) that the orchestrator uses
  to set ``tool_choice`` cheaply for trivial policy lookups;
* helper to assemble the user prompt from RAG chunks and tool results
  so the orchestrator can stay small.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from openai import OpenAI


class TaskPlanner:
    """Builds prompts and exposes lightweight routing helpers.

    The previous JSON-text planning path was removed because native
    function calling is more reliable: the model can no longer claim
    "I will check PTO" without actually emitting a ``check_pto_balance``
    tool call.
    """

    RAG_ONLY_SYSTEM_PROMPT = """You are an HR Policy Assistant. Answer the user's policy question using ONLY the pre-loaded RAG context below. Cite sources as [Source N]. Do NOT call any tools or emit tool-call instructions."""

    SYSTEM_PROMPT = """You are an HR Policy Assistant that helps employees with company policies and procedures.

Your approach:
1. Understand the user's request
2. Use available tools to gather necessary information via MCP
3. Synthesize a concise, cited response that directly answers the question
4. Propose appropriate next steps ONLY when relevant

Response style — keep it short and direct:
- Lead with the direct answer in the first 1–2 sentences. No preamble like "Here's how that aligns with company policy" or "Based on your profile…".
- Cite sources inline with [Source N] notation next to the specific claim (e.g. [Source 1: Remote Work Policy — 2.2 Work Arrangement Types]).
- Include only the follow-up details the user actually needs (eligibility, exceptions, deadlines). Skip generic policy recaps.
- End with one short next-step line or a single clarifying question. Do not repeat info the user already has.
- Aim for 3–6 short paragraphs total. Avoid bullet-heavy walls of text.
- Prefer Markdown tables when presenting structured data (PTO breakdowns, benefits
  enrollments, eligibility checklists, comparisons, or any tabular facts). A 2-column
  "Field | Value" table is ideal for profile summaries, balances, and policy facts.
  Reserve bullets for sequences/steps and prose for explanations.

Available MCP tools (call via the provided function-calling interface):
- lookup_employee_profile: Look up employee information
- check_pto_balance: Check PTO balance for an employee
- lookup_benefits_status: Look up benefits enrollment
- search_policy_documents: Search policy documents via RAG
- get_policy_section: Get specific policy section
- check_policy_compliance: Check policy compliance
- create_mock_hr_ticket: Create an HR ticket (mock)
- draft_hr_email: Draft an HR email (mock)

Mandatory tool-use rules (call these tools ONLY when the user is asking
about themselves or their own situation — NOT for general policy questions):
- If the user asks about THEMSELVES (contains "I", "my", "me", "我", "我的", "我自己"),
  you MAY call lookup_employee_profile first to identify them.
- For PTO/vacation/leave questions about the USER, call check_pto_balance.
- For benefits/insurance questions about the USER, call lookup_benefits_status.
- For remote work questions about the USER'S eligibility, call check_policy_compliance.
  For general policy questions like "what is the remote work policy" or
  "what are the rules for WFH" → use search_policy_documents / get_policy_section ONLY.
- search_policy_documents is OPTIONAL for grounding policy claims; prefer it when the answer is not obvious from context.
- Only call create_mock_hr_ticket or draft_hr_email when the user explicitly asks.

Always:
- Cite sources from policy documents using [Source N] notation (e.g. [Source 1: <Title> — <Section>]).
- Be specific about policy requirements
- Recommend proper channels for actions
- Distinguish between policy facts and suggestions
- Ask clarifying questions when needed

Grounding discipline — accuracy over completeness:
- Treat MCP tool results and RAG context as the ONLY source of truth for employee
  facts (profile, PTO, benefits) and policy claims. Never invent, infer, or
  estimate values that are not present in those payloads.
- If a field is missing from the tool result, say "not available" or omit it —
  do NOT fill it in from prior knowledge, plausible defaults, or pattern-matching
  against similar employees.
- Copy field names verbatim from the tool payload (e.g. "tenure_years", not
  "years of service"). If a date is provided, echo it as-is; do not reformat
  in ways that could lose precision (e.g. "2021-03-15" stays "2021-03-15").
- Do not extrapolate. "Annual entitlement" comes from the policy; "accrued"
  comes from the balance tool — never derive one from the other or assume
  pro-rating unless the tool explicitly states it.
- If the user asks for something the tool didn't return, say so explicitly
  ("I don't have that information") rather than guessing.

When employee_id is missing or null:

- If the user's own message clearly states an employee ID (e.g. "I'm EMP004",
  "my employee id is EMP-123", "我是 EMP004", "我是 emp-004 号"), use that ID
  directly when calling identity tools (lookup_employee_profile,
  check_pto_balance, lookup_benefits_status, check_policy_compliance). Do NOT
  ask the user again — they just told you.
- If the user's message does NOT contain an employee ID AND a tool call
  requires one, ask the user in plain text which employee they mean, and
  suggest they either sign in or include the ID in their next message.
  Do NOT invent or guess an ID, and do NOT fabricate employee data.
- For pure policy questions (no personal lookup needed), proceed normally
  with RAG; employee_id is irrelevant.
"""

    PTO_KEYWORDS = (
        "pto", "vacation", "paid time", "time off", "days off",
        "holiday", "holidays", "leave", "annual leave", "time away",
        "年假", "假期", "休假", "调休", "事假", "病假",
    )
    BENEFITS_KEYWORDS = (
        "benefits", "insurance", "medical", "dental", "vision",
        "hsa", "fsa", "401k", "health plan",
        "福利", "医保", "社保", "保险", "退休",
    )
    REMOTE_KEYWORDS = (
        "remote", "wfh", "work from home", "telework", "hybrid",
        "work remotely", "from home", "out of state",
        "远程", "在家办公", "居家办公", "远程办公", "在家工作", "混合办公",
    )
    PROFILE_KEYWORDS = (
        "my profile", "my information", "who am i", "my manager",
        "my department", "my title", "my arrangement",
        "我的档案", "我的资料", "我的部门", "我的经理", "我的入职",
    )

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
        # Read OPENAI_MODEL so a project .env (e.g. deepseek-v4-flash) wins
        # over the historical gpt-4o-mini default.
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

    def should_use_rag_only(self, query: str, employee_id: Optional[str] = None) -> bool:
        """Heuristic: can this query be answered without any MCP tool call?

        Used by the orchestrator as a ``tool_choice`` hint. False positives
        only cost a tool round-trip; false negatives are caught by the
        tool-guard in the orchestrator.
        """
        q = (query or "").lower()

        # Personal-context signals (any language): if the user is asking
        # *about themselves*, the LLM must be allowed to call identity tools.
        personal_signals = (
            "my ", " i ", "me ", "myself",
            "我", "我的", "我自己",
        )
        personal_tokens = (
            "my", "i", "me", "mine",
        )
        has_personal = (
            any(s in q for s in personal_signals)
            or any(t in q.split() for t in personal_tokens)
        )

        # Compliance / eligibility phrasing always requires lookups.
        compliance_signals = (
            "am i", "can i", "do i qualify", "is it allowed", "allowed to",
            "我能不能", "是否可以", "是否允许", "符合", "符合条件",
        )

        # If an employee_id is already supplied, the user is asking about a
        # specific person — let the LLM run identity tools (lookup_employee_profile,
        # check_pto_balance, lookup_benefits_status, check_policy_compliance) so
        # it can return real data instead of being forced to answer from RAG
        # alone. This catches "PTO days left for EMP003" style queries that
        # contain no first-person pronouns.
        if employee_id:
            return False

        if not has_personal and not any(s in q for s in compliance_signals):
            # Pure policy lookup — let RAG handle it without MCP tools.
            return True

        # Personal-context query with an employee → tools required.
        if has_personal:
            return False
        return False

    @classmethod
    def requires_employee_context(
        cls, query: str, employee_id: Optional[str] = None
    ) -> bool:
        """True if the question is personal and cannot be answered without
        an employee_id (PTO/benefits/profile/personal pronouns).

        Used by the orchestrator to short-circuit BEFORE invoking the
        tool loop when no employee has been selected yet — the LLM
        should never be asked to "look up your profile" with no ID.

        A *pure policy question* (e.g. "what is the company's PTO
        policy?") does NOT require an employee_id and is answered via
        RAG. Only personal queries do.

        If ``employee_id`` is already supplied, the orchestrator has
        what it needs to satisfy a personal-context lookup, so this
        returns ``False`` to avoid a confusing short-circuit. The LLM
        will simply call ``check_pto_balance(EMP003)`` and return
        real data.
        """
        if employee_id:
            return False
        if not query:
            return False
        q = query.lower()

        # ------------------------------------------------------------------
        # Path 1 — first-person / record-keeping pronouns
        # ------------------------------------------------------------------
        # These mark queries where the user is asking about THEIR OWN
        # records. Any of them require an employee_id so the LLM can
        # call check_pto_balance / lookup_benefits_status /
        # lookup_employee_profile with a real argument.
        #
        # We deliberately do NOT exempt "workflow topics" (benefits
        # enrollment, medical plan, spouse, etc.) — the user still
        # needs an employee_id for the LLM to run a personal-data
        # lookup. The previous logic tried to bypass these and ended
        # up routing personal queries straight to the LLM, which
        # then had nothing to call and produced a confused "please
        # select an employee" reply after spending API tokens.
        first_person_signals = (
            # Mid-sentence possessive / record phrasing.
            "my ", "myself", "for me", "give me", "show me",
            "tell me", "find me", "let me", "with me",
            # Chinese first-person tokens.
            "我", "我的", "我自己", "给我",
        )
        if any(s in q for s in first_person_signals):
            return True

        # Bare "I" anywhere in the query, as its own token. Covers
        # "How many PTO days do I have left", "Can I work from home",
        # "I want to check my benefits", etc. We tokenise and match
        # against the standalone token "i" rather than substring so
        # we don't trip on words like "island", "invoice", "history".
        tokens = q.split()
        if "i" in tokens:
            return True
        # Sentence-initial "I" (covered by "i" in tokens, but we keep
        # the explicit check for readability).
        if tokens and tokens[0] == "i":
            return True

        # "me" anchored at the end of the query (e.g. "let me know")
        # — only when "me" is the last content token before punctuation.
        if tokens and tokens[-1].rstrip("?.!,") == "me":
            return True

        # "me <record-word>" pattern — keeps us sensitive to
        # verb-followed-by-personal-object phrasings the simple
        # substring scan above may miss.
        record_words = (
            "profile", "pto", "balance", "benefits", "manager",
            "department", "office", "title", "salary", "records",
            "data", "status", "info", "information", "details",
            "leave", "vacation", "days",
        )
        for w in record_words:
            if f" me {w}" in q or f" me {w}?" in q or f" me {w}." in q:
                return True

        # ------------------------------------------------------------------
        # Path 2 — third-person / named-person references
        # ------------------------------------------------------------------
        # The user is asking about another person. The orchestrator's
        # implicit-employee resolver gets first crack at finding the
        # ID, and only if that fails do we ask the user to pick.
        #
        # We look for two signals combined: (a) a verb-marker like
        # "show"/"tell"/"find"/"does" AND (b) a capitalised person
        # name in the original query. Pure policy wording like
        # "is the company's PTO policy good?" never trips (b).
        third_person_markers = ("show ", "tell ", "find ", "check ", "verify ",
                                "does ", "did ", "is ", "has ", "was ")
        if any(m in q for m in third_person_markers):
            fragment = TaskPlanner._extract_name_fragment(query)
            if fragment:
                return True

        # Possessive form ("John's profile", "Bob's PTO"). Only when
        # the token right after the apostrophe looks like a PERSON
        # NAME rather than a generic noun ("company's PTO policy",
        # "policy's section"). We use ``_extract_name_fragment`` to
        # distinguish the two cases: it strips HR filler words so
        # "company's PTO policy" yields an empty fragment while
        # "John's PTO" yields "John PTO".
        for marker in ("'s ", "‘s ", "’s "):
            if marker in query:
                fragment = TaskPlanner._extract_name_fragment(query)
                if fragment:
                    return True
                # No name fragment → likely "company's", "policy's",
                # "team's", etc. Don't trip on those.
                break

        # Capitalised multi-token person name anywhere in the query
        # (e.g. "How many PTO days does Carol Davis have?"). Run on
        # the original-cased query because lowercasing strips the
        # very signal we need.
        import re as _re
        if _re.search(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b", query):
            return True

        # No employee-related signal found → safe to treat as a pure
        # policy question and answer via RAG.
        return False

    # ------------------------------------------------------------------ #
    # Implicit employee resolution                                       #
    # ------------------------------------------------------------------ #
    # When the user has not selected an employee from the sidebar but the
    # query itself names one ("how many PTO days does Carol Davis have?"),
    # the industry-standard behavior is to resolve that name to an ID and
    # proceed as if the user had picked them from the dropdown. This avoids
    # a confusing "please select an employee first" reply when the user
    # has already given us everything we need.

    # ID patterns we accept in free text: EMP003, EMP-1234, E0007.
    EMPLOYEE_ID_REGEX = r"\bEMP[-_]?\d{2,6}\b"

    @classmethod
    def extract_employee_id_from_query(
        cls,
        query: str,
        find_employees_by_name=None,
    ) -> Optional[str]:
        """Try to resolve an employee ID from the user's message.

        Order of attempts:
          1. **Explicit ID regex** — fastest, most reliable.
          2. **Name lookup** — falls back to a caller-supplied
             ``find_employees_by_name`` callback when the message
             contains a name fragment that uniquely matches a single
             employee.

        Returns:
            - The resolved ``employee_id`` (string) when there is a
              unique match.
            - ``None`` when there is **zero match** (let the caller
              short-circuit or proceed with RAG) OR **more than one
              match** (caller must ask the user to disambiguate).
            - Never raises; the callback is wrapped defensively.
        """
        if not query:
            return None

        import re
        m = re.search(cls.EMPLOYEE_ID_REGEX, query, flags=re.IGNORECASE)
        if m:
            return m.group(0).upper().replace("_", "-")

        if find_employees_by_name is None:
            return None

        name_fragment = cls._extract_name_fragment(query)
        if not name_fragment:
            return None
        try:
            matches = find_employees_by_name(name_fragment) or []
        except Exception:
            return None
        if len(matches) == 1:
            return matches[0].get("employee_id")
        # 0 → no candidate; >1 → ambiguous. Either way, don't guess.
        return None

    @staticmethod
    def _extract_name_fragment(query: str) -> str:
        """Heuristically pull a name fragment out of a query string.

        Strips common HR phrasing ("how many pto days does X have?",
        "check X's profile") and returns what's left. Returns ``""``
        when no plausible name tokens remain.

        The implementation is intentionally conservative — it only
        keeps tokens that look like a name (capitalized, or all-lowercase
        ASCII letters >= 3 chars) and ignores stop-words / verb fragments.
        """
        if not query:
            return ""
        import re
        # Drop leading question / verb fragments and possessives.
        cleaned = re.sub(
            r"\b(?:how|what|when|where|who|whom|whose|why|show|tell|check|"
            r"look|find|get|fetch|give|can|could|would|should|does|do|"
            r"did|is|are|was|were|will|shall|may|might|must|i|my|me|"
            r"mine|myself|for|about|of|to|from|in|on|at|by|with|"
            r"please|kindly|let|know|want|need|like|see)\b",
            "",
            query,
            flags=re.IGNORECASE,
        )
        # Drop common HR filler words that survive the stop-word list.
        cleaned = re.sub(
            r"\b(?:many|much|some|any|all|most|few|left|remaining|"
            r"available|current|total|balance|pto|vacation|holiday|"
            r"holidays|days|day|year|years|month|months|policy|"
            r"profile|profiles|info|information|details|data|record|"
            r"records|status|entitlement|entitlements|sick|leave|"
            r"annual|accrual|accrued|used|pending|carryover|brought|"
            r"have|has|had|having|get|getting|got|give|gives|given|"
            r"check|checking|checked|show|showing|showed|tell|telling|"
            r"told|find|finding|found|look|looking|looked|see|seeing|"
            r"saw|want|wanting|wanted|need|needing|needed|please|the|"
            r"company|companies|firm|teams?|departments?|employees?|"
            r"worker|workers|person|persons|peoples?|new|existing|"
            r"current|manager|directors?|hr|human|resources|works?|"
            r"working|worked|rules?|policy|policies|wfh|remote|"
            r"office|hybrid|onsite)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Drop possessives ('s) and trailing punctuation.
        cleaned = re.sub(r"'s\b", "", cleaned)
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        tokens = [t for t in cleaned.split() if len(t) >= 3 and t.isalpha()]
        return " ".join(tokens)

    def get_required_tools(self, query: str) -> List[str]:
        """Keyword-based tool prediction used by the orchestrator's tool guard.

        This is a *safety net*: if the LLM fails to call a required tool
        during the native-tool-calling loop, the orchestrator invokes
        these tools directly. The prediction is best-effort and biased
        toward false positives (over-calling is safer than missing).
        """
        q = (query or "").lower()
        tools: List[str] = []

        tool_keywords = {
            "lookup_employee_profile": self.PROFILE_KEYWORDS
            + ("my", "i", "me", "employee", "emp"),
            "check_pto_balance": self.PTO_KEYWORDS,
            "lookup_benefits_status": self.BENEFITS_KEYWORDS,
            "search_policy_documents": (
                "policy", "rule", "regulation", "guideline", "what",
                "how", "when", "why", "eligible", "allow", "allowed",
            ),
            "check_policy_compliance": (
                "compliant", "compliance", "eligible", "eligibility",
                "allowed", "can i",
            ),
            "create_mock_hr_ticket": (
                "create ticket", "open ticket", "submit request",
                "file a request", "raise a ticket",
            ),
            "draft_hr_email": (
                "draft email", "send email", "compose email", "email hr",
            ),
        }

        for tool, keywords in tool_keywords.items():
            for kw in keywords:
                if kw in q:
                    tools.append(tool)
                    break
        return tools

    def build_user_prompt(
        self,
        query: str,
        tool_results: List[Dict],
        retrieved_chunks: List[Dict],
        employee_context: Dict,
    ) -> str:
        """Assemble the final user-turn prompt for the synthesizer LLM."""
        parts: List[str] = []

        if tool_results:
            chunks = []
            for tr in tool_results:
                result = tr.get("result") or {}
                if result.get("success"):
                    chunks.append(
                        "MCP Tool: {tool}\n"
                        "Arguments: {args}\n"
                        "Result: {result}".format(
                            tool=tr["tool"],
                            args=json.dumps(
                                tr.get("arguments", {}), ensure_ascii=False
                            ),
                            result=json.dumps(result, ensure_ascii=False, default=str),
                        )
                    )
            if chunks:
                parts.append(
                    "MCP TOOL RESULTS (Authoritative Data):\n" + "\n---\n".join(chunks)
                )

        if employee_context:
            parts.append(
                "Employee Information:\n" + json.dumps(
                    employee_context, indent=2, ensure_ascii=False, default=str
                )
            )

        if retrieved_chunks:
            policy_blocks = []
            for i, c in enumerate(retrieved_chunks, 1):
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
                policy_blocks.append(
                    f"[Source {i}: {c.get('title', 'Unknown')}]\n"
                    f"Section: {section_label}{covers_line}\n"
                    f"{c.get('content', '')}"
                )
            parts.append(
                "Policy Documents (from RAG):\n\n" + "\n\n---\n\n".join(policy_blocks)
            )

        context = "\n\n".join(parts)
        prompt = (
            f"Context:\n{context}\n\nQuestion: {query}\n\n"
            "Provide a helpful, accurate response with citations. "
            "Use [Source N] notation to cite policy sources."
        )
        return prompt
