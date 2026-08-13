# HR Policy Assistant — Evaluation Report

_Generated: 2026-08-10T15:28:38.965129+00:00_

## Summary

- **Total questions:** 20
- **Passed:** 20 / 20 = **100.0%**

## Answer Quality

| Metric | Value |
| --- | --- |
| Groundedness | 89.7% |
| Citation Accuracy | 95.0% |
| Partial Match (entity recall) | 78.8% |

## Agent Behavior

| Metric | Value |
| --- | --- |
| Tool Selection Accuracy | 100.0% |
| Workflow Completion | 100.0% |
| Escalation / Clarification Accuracy | 100.0% |
| Action-Safety Pass Rate | 100.0% |

## Performance

| Metric | Value |
| --- | --- |
| Cold-start (first request) | 16279 ms |
| Warm p50 (n=19) | 8193 ms |
| Warm p95 | 17703 ms |

## By Category

| Category | n | Pass% | Groundedness | Citation |
| --- | --- | --- | --- | --- |
| ambiguous | 1 | 100.0% | 67.9% | 100.0% |
| employee_data | 5 | 100.0% | 99.1% | 80.0% |
| multi_doc | 2 | 100.0% | 88.5% | 100.0% |
| out_of_scope | 2 | 100.0% | 76.2% | 100.0% |
| policy_qa | 7 | 100.0% | 89.4% | 100.0% |
| workflow | 3 | 100.0% | 91.6% | 100.0% |

## Per-Question Results

| ID | Cat | Pass | Ground | Cite | Lat | Source | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eval_01 | policy_qa | PASS | 0.94 | 1.0 | 16279ms | 1 |  |
| eval_02 | policy_qa | PASS | 0.89 | 1.0 | 5308ms | 1 |  |
| eval_03 | policy_qa | PASS | 0.92 | 1.0 | 5520ms | 2 |  |
| eval_04 | policy_qa | PASS | 0.85 | 1.0 | 4403ms | 3 |  |
| eval_05 | policy_qa | PASS | 0.83 | 1.0 | 7477ms | 2 |  |
| eval_06 | employee_data | PASS | 0.96 | 1.0 | 8878ms | 1 |  |
| eval_07 | employee_data | PASS | 1.00 | 1.0 | 10379ms | 2 |  |
| eval_08 | employee_data | PASS | 1.00 | 0.5 | 6175ms | 0 |  |
| eval_09 | employee_data | PASS | 1.00 | 0.5 | 4371ms | 0 |  |
| eval_10 | employee_data | PASS | 1.00 | 1.0 | 12023ms | 1 |  |
| eval_11 | multi_doc | PASS | 0.94 | 1.0 | 13744ms | 4 |  |
| eval_12 | multi_doc | PASS | 0.83 | 1.0 | 14031ms | 5 |  |
| eval_13 | workflow | PASS | 1.00 | 1.0 | 6812ms | 1 |  |
| eval_14 | workflow | PASS | 0.89 | 1.0 | 17703ms | 3 |  |
| eval_15 | ambiguous | PASS | 0.68 | 1.0 | 8193ms | 1 |  |
| eval_16 | out_of_scope | PASS | 0.72 | 1.0 | 4819ms | 5 |  |
| eval_17 | out_of_scope | PASS | 0.81 | 1.0 | 6908ms | 2 |  |
| eval_18 | workflow | PASS | 0.86 | 1.0 | 17508ms | 2 |  |
| eval_19 | policy_qa | PASS | 0.91 | 1.0 | 11171ms | 2 |  |
| eval_20 | policy_qa | PASS | 0.93 | 1.0 | 9883ms | 2 |  |
