"""Data-onboarding audit for messy bank transaction files.

Synthetic-data portfolio demo. Standard library only.
"""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

REQUIRED = ("txn_id", "date", "account", "amount", "status")
STATUSES = {"SUCCESS", "PENDING", "FAILED", "RETURNED"}


@dataclass
class Issue:
    row: int
    txn_id: str
    reason: str


@dataclass
class AuditReport:
    total_rows: int
    clean_rows: int
    duplicate_rows: int
    invalid_rows: int
    quality_score: float
    clean_total: str
    status_counts: dict[str, int]
    issues: list[Issue]

    def to_dict(self) -> dict:
        return asdict(self)


def audit_csv_text(text: str) -> tuple[AuditReport, list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text.strip()))
    if reader.fieldnames is None:
        raise ValueError("CSV header is missing")
    missing = [name for name in REQUIRED if name not in reader.fieldnames]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    seen: set[str] = set()
    clean: list[dict[str, str]] = []
    issues: list[Issue] = []
    duplicates = 0
    invalid = 0
    total = Decimal("0")
    statuses: Counter[str] = Counter()
    rows = list(reader)

    for index, raw in enumerate(rows, start=2):
        row = {key: (value or "").strip() for key, value in raw.items() if key}
        txn_id = row.get("txn_id", "")
        reasons: list[str] = []

        if not txn_id:
            reasons.append("missing txn_id")
        elif txn_id in seen:
            reasons.append("duplicate txn_id")
            duplicates += 1
        else:
            seen.add(txn_id)

        if not row.get("date"):
            reasons.append("missing date")
        if not row.get("account"):
            reasons.append("missing account")
        if row.get("status") not in STATUSES:
            reasons.append("unknown status")

        amount = None
        try:
            amount = Decimal(row.get("amount", ""))
        except (InvalidOperation, ValueError):
            reasons.append("invalid amount")

        if reasons:
            if reasons != ["duplicate txn_id"]:
                invalid += 1
            issues.extend(Issue(index, txn_id or "(blank)", reason) for reason in reasons)
            continue

        assert amount is not None
        clean.append(row)
        total += amount
        statuses[row["status"]] += 1

    quality = round((len(clean) / len(rows) * 100) if rows else 100.0, 2)
    report = AuditReport(
        total_rows=len(rows),
        clean_rows=len(clean),
        duplicate_rows=duplicates,
        invalid_rows=invalid,
        quality_score=quality,
        clean_total=str(total.quantize(Decimal("0.01"))),
        status_counts=dict(sorted(statuses.items())),
        issues=issues,
    )
    return report, clean


def audit_file(input_path: str | Path, clean_path: str | Path | None = None) -> AuditReport:
    report, clean = audit_csv_text(Path(input_path).read_text(encoding="utf-8"))
    if clean_path:
        with Path(clean_path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUIRED)
            writer.writeheader()
            writer.writerows(clean)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Audit a messy transactions CSV")
    parser.add_argument("input", nargs="?", default="data/transactions.csv")
    parser.add_argument("--clean", default="clean.csv")
    args = parser.parse_args()
    print(json.dumps(audit_file(args.input, args.clean).to_dict(), indent=2))
