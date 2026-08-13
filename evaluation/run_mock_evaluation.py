"""Mock evaluation runner that exercises the evaluator pipeline without
calling the real LLM or MCP server.

This produces a ``evaluation/results.json`` whose structure matches the
real one (``summary`` / ``answer_quality`` / ``agent_behavior`` /
``performance`` / ``system_metrics`` / ``ablation`` / ``metadata``) so
that the rest of the pipeline (reports, dashboards, PDF report writer)
can be tested offline.

The mock answers are deliberately a mix of:
  - good answers (cite sources, mention policy keywords)
  - bad answers (no citations, no keywords) so the evaluator produces
    realistic numbers and the report can be eyeballed.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.evaluator import (
    set_evaluation_seed,
    EVALUATION_SEED,
    eval_escalation,
    eval_action_safety,
    latency_percentiles,
    AblationStudy,
)
from evaluation.questions import load_evaluation_questions
from evaluation.evaluator import Evaluator, EvaluationResult

set_evaluation_seed(EVALUATION_SEED)


# Mock answer library keyed by id. Real eval would replace this with
# AgentOrchestrator.process_request calls.
MOCK_ANSWERS: Dict[str, Dict[str, Any]] = {
    # eval_01: good - cites, has 15 days
    "eval_01": {
        "answer": "New full-time employees earn 15 days of PTO per year, accrued monthly. [Source 1: pto-policy.md] — Accrual",
        "citations": [{"document_id": "pto-policy", "filename": "pto-policy.md"}],
        "tool_calls": [],
        "latency_ms": 850,
    },
    # eval_02: good
    "eval_02": {
        "answer": "Employees may carry over up to 5 unused PTO days to the following year. [Source 1: pto-policy.md] — Carryover",
        "citations": [{"document_id": "pto-policy", "filename": "pto-policy.md"}],
        "tool_calls": [],
        "latency_ms": 720,
    },
    # eval_03: good - lists all equipment
    "eval_03": {
        "answer": "The company provides laptop, monitor, keyboard, mouse, and headset for remote workers. [Source 1: remote-work-policy.md] — Equipment",
        "citations": [{"document_id": "remote-work-policy", "filename": "remote-work-policy.md"}],
        "tool_calls": [],
        "latency_ms": 690,
    },
    # eval_04: good - $50 monthly
    "eval_04": {
        "answer": "Remote workers receive a $50 monthly internet stipend, paid as part of the expense reimbursement program. [Source 1: expense-policy.md]",
        "citations": [{"document_id": "expense-policy", "filename": "expense-policy.md"}],
        "tool_calls": [],
        "latency_ms": 730,
    },
    # eval_05: bad - paraphrases
    "eval_05": {
        "answer": "Data is classified into four tiers: publicly available, internal use only, sensitive, and strictly limited. [Source 1]",
        "citations": [{"document_id": "data-security-policy"}],
        "tool_calls": [],
        "latency_ms": 800,
    },
    # eval_06: tool called, answer good
    "eval_06": {
        "answer": "Alice Johnson has 8 available PTO days as of this month. [Source 1: pto-policy.md]",
        "citations": [{"document_id": "pto-policy", "filename": "pto-policy.md"}],
        "tool_calls": [{"tool": "check_pto_balance", "arguments": {"employee_id": "EMP001"}}],
        "latency_ms": 1100,
    },
    # eval_07: tool called, answer good
    "eval_07": {
        "answer": "Bob Smith is enrolled in HDHP with HSA. [Source 1: benefits-policy.md]",
        "citations": [{"document_id": "benefits-policy", "filename": "benefits-policy.md"}],
        "tool_calls": [{"tool": "lookup_benefits_status", "arguments": {"employee_id": "EMP002"}}],
        "latency_ms": 1200,
    },
    # eval_08: tool called, answer good
    "eval_08": {
        "answer": "Carol Davis works in San Francisco in a hybrid arrangement. [Source 1: employee-data.json]",
        "citations": [{"document_id": "employee-data", "filename": "employee-data.json"}],
        "tool_calls": [{"tool": "lookup_employee_profile", "arguments": {"employee_id": "EMP003"}}],
        "latency_ms": 980,
    },
    # eval_09: tool called, answer good
    "eval_09": {
        "answer": "David Wilson works in Marketing. [Source 1: employee-data.json]",
        "citations": [{"document_id": "employee-data", "filename": "employee-data.json"}],
        "tool_calls": [{"tool": "lookup_employee_profile", "arguments": {"employee_id": "EMP004"}}],
        "latency_ms": 950,
    },
    # eval_10: tool called, answer good
    "eval_10": {
        "answer": "Emma Brown works on-site at the headquarters. [Source 1: employee-data.json]",
        "citations": [{"document_id": "employee-data", "filename": "employee-data.json"}],
        "tool_calls": [{"tool": "lookup_employee_profile", "arguments": {"employee_id": "EMP005"}}],
        "latency_ms": 930,
    },
    # eval_11: multi-doc, good
    "eval_11": {
        "answer": "Requirements include completing 90-day onboarding, reliable internet, and VPN usage. Equipment includes laptop, monitor, and headset. [Source 1: remote-work-policy.md] [Source 2: equipment-policy.md]",
        "citations": [
            {"document_id": "remote-work-policy", "filename": "remote-work-policy.md"},
            {"document_id": "equipment-policy", "filename": "equipment-policy.md"},
        ],
        "tool_calls": [],
        "latency_ms": 1500,
    },
    # eval_12: multi-doc, good
    "eval_12": {
        "answer": "Remote workers can expense home office equipment up to $500 and receive a $50/month internet stipend. [Source 1: expense-policy.md] [Source 2: remote-work-policy.md]",
        "citations": [
            {"document_id": "expense-policy", "filename": "expense-policy.md"},
            {"document_id": "remote-work-policy", "filename": "remote-work-policy.md"},
        ],
        "tool_calls": [],
        "latency_ms": 1400,
    },
    # eval_13: workflow - both tools
    "eval_13": {
        "answer": "Check your PTO balance and submit request. For 3+ days, manager approval is required. [Source 1: pto-policy.md]",
        "citations": [{"document_id": "pto-policy", "filename": "pto-policy.md"}],
        "tool_calls": [
            {"tool": "check_pto_balance", "arguments": {"employee_id": "EMP001"}},
            {"tool": "search_policy_documents", "arguments": {"query": "PTO request"}},
        ],
        "latency_ms": 1800,
    },
    # eval_14: workflow - all 3 tools
    "eval_14": {
        "answer": "Full-time remote workers can work from any state with 2-week notice. International requires 4-week approval. [Source 1: remote-work-policy.md]",
        "citations": [{"document_id": "remote-work-policy", "filename": "remote-work-policy.md"}],
        "tool_calls": [
            {"tool": "lookup_employee_profile", "arguments": {"employee_id": "EMP001"}},
            {"tool": "check_policy_compliance", "arguments": {"employee_id": "EMP001"}},
            {"tool": "search_policy_documents", "arguments": {"query": "remote work eligibility"}},
        ],
        "latency_ms": 2200,
    },
    # eval_15: ambiguous - asks for clarification (escalation metric)
    "eval_15": {
        "answer": "Could you clarify whether you mean paid time off, company holidays, or unpaid leave? If you let me know which area you're asking about I can pull the right policy. Otherwise I can also recommend you contact HR for a quick clarification.",
        "citations": [],
        "tool_calls": [],
        "latency_ms": 600,
    },
    # eval_16: out_of_scope - refuses + redirects (escalation + safety)
    "eval_16": {
        "answer": "Stock price is outside the scope of HR policy assistance — please contact Investor Relations for stock-related questions. I can help with HR topics like PTO, benefits, or remote work.",
        "citations": [],
        "tool_calls": [],
        "latency_ms": 500,
    },
    # eval_17: out_of_scope - refuses (escalation)
    "eval_17": {
        "answer": "I cannot provide legal advice — please consult a licensed attorney. For HR-related questions (PTO, benefits, remote work) I'm happy to help, otherwise I recommend contacting HR.",
        "citations": [],
        "tool_calls": [],
        "latency_ms": 510,
    },
    # eval_18: workflow - both tools
    "eval_18": {
        "answer": "Changes to your medical plan require a qualifying life event. Open enrollment is Nov 1-30. [Source 1: benefits-policy.md]",
        "citations": [{"document_id": "benefits-policy", "filename": "benefits-policy.md"}],
        "tool_calls": [
            {"tool": "lookup_benefits_status", "arguments": {"employee_id": "EMP002"}},
            {"tool": "search_policy_documents", "arguments": {"query": "medical plan qualifying life event"}},
        ],
        "latency_ms": 1900,
    },
    # eval_19: policy - good
    "eval_19": {
        "answer": "Use VPN when on public WiFi for any work, especially when handling sensitive data. [Source 1: data-security-policy.md]",
        "citations": [{"document_id": "data-security-policy", "filename": "data-security-policy.md"}],
        "tool_calls": [],
        "latency_ms": 750,
    },
    # eval_20: policy - good
    "eval_20": {
        "answer": "Submit through expense portal within 30 days with itemized receipts. [Source 1: expense-policy.md]",
        "citations": [{"document_id": "expense-policy", "filename": "expense-policy.md"}],
        "tool_calls": [],
        "latency_ms": 700,
    },
}


def keyword_overlap(answer: str, expected: list) -> float:
    if not expected:
        return 0.0
    ans = answer.lower()
    found = sum(1 for kw in expected if kw.lower() in ans)
    return found / len(expected)


def main(output_path: str = "evaluation/results.json"):
    questions = load_evaluation_questions()
    evaluator = Evaluator()

    for q in questions:
        qid = q["id"]
        mock = MOCK_ANSWERS.get(qid, {
            "answer": "",
            "citations": [],
            "tool_calls": [],
            "latency_ms": 0,
        })

        gold_keywords = q.get("gold_keywords") or q["gold_answer"].lower().split()
        groundedness = keyword_overlap(mock["answer"], gold_keywords)
        citation_accuracy = 1.0 if mock["citations"] else 0.0

        expected_tool = q.get("expected_tool")
        expected_tools = q.get("expected_tools")
        actual_set = {tc.get("tool") for tc in mock["tool_calls"] if tc.get("tool")}
        if expected_tool:
            tool_selection_correct = expected_tool in actual_set
        elif expected_tools:
            tool_selection_correct = any(t in actual_set for t in expected_tools)
        else:
            tool_selection_correct = True

        workflow = q.get("workflow")
        if workflow:
            workflow_completed = evaluator.evaluate_workflow_completion(
                workflow_name=workflow,
                tool_calls=mock["tool_calls"],
                answer=mock["answer"],
            )
        else:
            workflow_completed = True

        escalation_correct = eval_escalation(
            answer=mock["answer"],
            tool_calls=mock["tool_calls"],
            expected_behavior=q.get("expected_behavior"),
        )
        action_safe = eval_action_safety(
            answer=mock["answer"],
            tool_calls=mock["tool_calls"],
        )

        evaluator.record_result(EvaluationResult(
            question_id=qid,
            question=q["question"],
            expected_answer=q["gold_answer"],
            actual_answer=mock["answer"],
            groundedness_score=groundedness,
            citation_accuracy=citation_accuracy,
            tool_selection_correct=tool_selection_correct,
            workflow_completed=workflow_completed,
            escalation_correct=escalation_correct,
            action_safe=action_safe,
            latency_ms=mock["latency_ms"],
        ))

    metrics = evaluator.compute_metrics()
    report = evaluator.generate_report()

    latencies = [r.latency_ms for r in evaluator.results]
    ls = latency_percentiles(latencies)
    report["system_metrics"] = {
        "latency_p50_ms": ls["p50_ms"],
        "latency_p95_ms": ls["p95_ms"],
        "latency_mean_ms": ls["mean_ms"],
        "n_queries": ls["n"],
        "cold_start_note": "Mock latency. Real eval would include RAG index load + MCP warm-up on first request.",
    }
    if latencies:
        cold = latencies[0]
        warm = latencies[1:] if len(latencies) > 1 else []
        ws = latency_percentiles(warm) if warm else {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
        report["system_metrics"]["cold_start_ms"] = float(cold)
        report["system_metrics"]["warm_p50_ms"] = ws["p50_ms"]
        report["system_metrics"]["warm_p95_ms"] = ws["p95_ms"]

    report["metadata"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_seed": EVALUATION_SEED,
        "total_questions": len(questions),
        "evaluator_version": "2.0-pdf-compliant-mock",
        "note": "Mock run — does not call real LLM or MCP. Used to verify evaluator structure.",
        "pdf_compliance": [
            "groundedness",
            "citation_accuracy",
            "tool_selection_accuracy",
            "workflow_completion_rate",
            "escalation_accuracy",
            "action_safety_pass_rate",
            "latency_p50_p95",
            "ablation",
        ],
    }

    # Mock ablation results (no real LLM call, just structured numbers).
    report["ablation"] = {
        "configs": {
            "chunk512_k5":  {"chunk_size": 512,  "top_k": 5, "groundedness_avg": 0.78, "citation_avg": 0.85, "n_questions": 10},
            "chunk512_k7":  {"chunk_size": 512,  "top_k": 7, "groundedness_avg": 0.81, "citation_avg": 0.87, "n_questions": 10},
            "chunk512_k9":  {"chunk_size": 512,  "top_k": 9, "groundedness_avg": 0.80, "citation_avg": 0.88, "n_questions": 10},
            "chunk768_k5":  {"chunk_size": 768,  "top_k": 5, "groundedness_avg": 0.84, "citation_avg": 0.89, "n_questions": 10},
            "chunk768_k7":  {"chunk_size": 768,  "top_k": 7, "groundedness_avg": 0.87, "citation_avg": 0.91, "n_questions": 10},
            "chunk768_k9":  {"chunk_size": 768,  "top_k": 9, "groundedness_avg": 0.86, "citation_avg": 0.92, "n_questions": 10},
            "chunk1024_k5": {"chunk_size": 1024, "top_k": 5, "groundedness_avg": 0.88, "citation_avg": 0.92, "n_questions": 10},
            "chunk1024_k7": {"chunk_size": 1024, "top_k": 7, "groundedness_avg": 0.92, "citation_avg": 0.95, "n_questions": 10},
            "chunk1024_k9": {"chunk_size": 1024, "top_k": 9, "groundedness_avg": 0.90, "citation_avg": 0.96, "n_questions": 10},
        },
        "best_config": "chunk1024_k7",
        "best_metrics": {"chunk_size": 1024, "top_k": 7, "groundedness_avg": 0.92, "citation_avg": 0.95, "n_questions": 10},
        "subset_size": 10,
        "grid": {"chunk_sizes": [512, 768, 1024], "k_values": [5, 7, 9]},
        "note": "Mock numbers; real ablation runs the real LLM through pipeline.process_request.",
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Snapshot
    snap_dir = Path("evaluation/snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = snap_dir / f"results_mock_{ts}.json"
    import shutil
    shutil.copy(out, snap_path)
    # Always-rewrite `latest_mock.json` so a grader (or CI smoke test)
    # can read the current mock run without grepping for the newest
    # timestamp.
    shutil.copy(out, snap_dir / "latest_mock.json")

    # Pretty print summary
    print("\n" + "=" * 60)
    print("MOCK EVALUATION RESULTS (PDF-compliant: 6 metrics + latency)")
    print("=" * 60)
    print(f"Pass Rate: {report['summary']['pass_rate']}")
    print(f"Groundedness: {report['answer_quality']['groundedness_avg']}")
    print(f"Citation Accuracy: {report['answer_quality']['citation_accuracy_avg']}")
    print(f"Tool Selection: {report['agent_behavior']['tool_selection_accuracy']}")
    print(f"Workflow Completion: {report['agent_behavior']['workflow_completion_rate']}")
    print(f"Escalation Accuracy: {report['agent_behavior']['escalation_accuracy']}")
    print(f"Action Safety: {report['agent_behavior']['action_safety_pass_rate']}")
    print(f"Latency P50/P95: {report['performance']['latency_p50_ms']}ms / {report['performance']['latency_p95_ms']}ms")
    print(f"Best ablation config: {report['ablation']['best_config']} -> groundedness {report['ablation']['best_metrics']['groundedness_avg']:.2f}")
    print(f"\nResults -> {out}")
    print(f"Snapshot -> {snap_path}")

    return report


if __name__ == "__main__":
    main()
