import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bank_ops import BankOpsCopilot
from data_onboarding import audit_csv_text


class DataOnboardingTests(unittest.TestCase):
    def test_duplicates_and_invalid_rows_are_removed(self):
        report, clean = audit_csv_text(
            """txn_id,date,account,amount,status
TXN1,2026-12-01,ACC1,10.00,SUCCESS
TXN1,2026-12-01,ACC1,10.00,SUCCESS
TXN2,2026-12-01,ACC2,abc,SUCCESS
TXN3,2026-12-01,ACC3,5.50,PENDING
"""
        )
        self.assertEqual(report.total_rows, 4)
        self.assertEqual(report.clean_rows, 2)
        self.assertEqual(report.duplicate_rows, 1)
        self.assertEqual(report.invalid_rows, 1)
        self.assertEqual(report.clean_total, "15.50")
        self.assertEqual([row["txn_id"] for row in clean], ["TXN1", "TXN3"])


class BankOpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.copilot = BankOpsCopilot.from_json(ROOT / "data/sops.json")

    def test_authorised_answer_has_citation(self):
        answer = self.copilot.ask("customer debited twice duplicate payment", "payments-analyst")
        self.assertFalse(answer.escalate)
        self.assertEqual(answer.citations[0].document_id, "SOP-PAY-002")
        self.assertTrue(answer.audit["human_approval_required"])

    def test_acl_filters_before_ranking(self):
        answer = self.copilot.ask("sanctions watchlist payment hold", "payments-analyst")
        self.assertNotIn("SOP-PAY-005", [c.document_id for c in answer.citations])

    def test_unknown_question_escalates(self):
        answer = self.copilot.ask("office cafeteria menu tomorrow", "payments-analyst")
        self.assertTrue(answer.escalate)


if __name__ == "__main__":
    unittest.main()
