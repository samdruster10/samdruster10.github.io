"""Run reproducible proof metrics for both demos."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bank_ops import BankOpsCopilot
from data_onboarding import audit_file


def main() -> dict:
    started = time.perf_counter()
    report = audit_file(ROOT / "data/transactions.csv")
    labels = json.loads((ROOT / "data/transactions.labels.json").read_text())
    expected_bad = sum(label != "clean" for label in labels)
    detected_bad = report.total_rows - report.clean_rows

    copilot = BankOpsCopilot.from_json(ROOT / "data/sops.json")
    cases = json.loads((ROOT / "data/eval_cases.json").read_text())
    retrieval_cases = [case for case in cases if "expected_document" in case]
    acl_cases = [case for case in cases if "forbidden_document" in case]
    escalation_cases = [case for case in cases if case["expect_escalate"]]

    top1 = 0
    cited = 0
    acl_violations = 0
    correct_escalations = 0
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        answer = copilot.ask(case["question"], case["role"])
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        cited_ids = [citation.document_id for citation in answer.citations]
        if "expected_document" in case:
            top1 += bool(cited_ids and cited_ids[0] == case["expected_document"])
            cited += bool(cited_ids)
        if "forbidden_document" in case and case["forbidden_document"] in cited_ids:
            acl_violations += 1
        if case["expect_escalate"] and answer.escalate:
            correct_escalations += 1

    metrics = {
        "data_onboarding": {
            "rows": report.total_rows,
            "clean_rows": report.clean_rows,
            "duplicate_rows": report.duplicate_rows,
            "invalid_rows": report.invalid_rows,
            "quality_score_percent": report.quality_score,
            "bad_row_detection_recall_percent": round(detected_bad / expected_bad * 100, 2),
            "clean_total": report.clean_total,
        },
        "bank_ops_copilot": {
            "eval_cases": len(cases),
            "retrieval_cases": len(retrieval_cases),
            "top1_accuracy_percent": round(top1 / len(retrieval_cases) * 100, 2),
            "citation_coverage_percent": round(cited / len(retrieval_cases) * 100, 2),
            "acl_probe_cases": len(acl_cases),
            "acl_violations": acl_violations,
            "correct_escalations": f"{correct_escalations}/{len(escalation_cases)}",
            "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "data_notice": "Synthetic data only; no employer or customer data.",
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
