"""ACL-filtered Bank Ops Copilot retrieval demo.

This is a deterministic, synthetic-data demonstration of the control pattern:
retrieve only documents the analyst's role may see, cite every suggestion,
score confidence, and escalate instead of guessing. It is not a production LLM.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"a", "an", "and", "for", "how", "in", "is", "of", "on", "the", "to", "what", "when", "with"}


def tokens(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOP and len(token) > 2]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str
    roles: tuple[str, ...]
    action: str


@dataclass
class Citation:
    document_id: str
    title: str
    score: float


@dataclass
class Answer:
    question: str
    role: str
    suggestion: str
    confidence: float
    escalate: bool
    citations: list[Citation]
    audit: dict

    def to_dict(self) -> dict:
        return asdict(self)


class BankOpsCopilot:
    def __init__(self, documents: list[Document], threshold: float = 0.22):
        self.documents = documents
        self.threshold = threshold
        self._doc_tokens = {doc.id: Counter(tokens(doc.title + " " + doc.body)) for doc in documents}
        df: Counter[str] = Counter()
        for counts in self._doc_tokens.values():
            df.update(counts.keys())
        total = max(len(documents), 1)
        self._idf = {term: math.log((total + 1) / (count + 1)) + 1 for term, count in df.items()}

    @classmethod
    def from_json(cls, path: str | Path) -> "BankOpsCopilot":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Document(**{**item, "roles": tuple(item["roles"])}) for item in raw])

    def _score(self, query_terms: list[str], doc: Document) -> float:
        counts = self._doc_tokens[doc.id]
        if not query_terms or not counts:
            return 0.0
        numerator = sum(counts.get(term, 0) * self._idf.get(term, 1.0) for term in set(query_terms))
        denominator = math.sqrt(sum((count * self._idf.get(term, 1.0)) ** 2 for term, count in counts.items()))
        return numerator / denominator if denominator else 0.0

    def ask(self, question: str, role: str, top_k: int = 3) -> Answer:
        # ACL filtering happens before ranking: restricted documents never enter retrieval.
        allowed = [doc for doc in self.documents if role in doc.roles]
        query_terms = tokens(question)
        ranked = sorted(
            ((self._score(query_terms, doc), doc) for doc in allowed),
            key=lambda pair: pair[0],
            reverse=True,
        )
        ranked = [(score, doc) for score, doc in ranked if score > 0][:top_k]
        best_score = ranked[0][0] if ranked else 0.0
        confidence = round(min(0.99, best_score / (best_score + 0.35)) if best_score else 0.0, 3)
        escalate = not ranked or best_score < self.threshold

        if escalate:
            suggestion = "Escalate to a senior analyst. No sufficiently relevant authorised SOP was found."
        else:
            suggestion = ranked[0][1].action

        citations = [Citation(doc.id, doc.title, round(score, 4)) for score, doc in ranked]
        return Answer(
            question=question,
            role=role,
            suggestion=suggestion,
            confidence=confidence,
            escalate=escalate,
            citations=citations,
            audit={
                "allowed_documents": len(allowed),
                "retrieved_document_ids": [citation.document_id for citation in citations],
                "acl_filtered_before_ranking": True,
                "human_approval_required": True,
            },
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ask the synthetic Bank Ops Copilot")
    parser.add_argument("question")
    parser.add_argument("--role", default="payments-analyst")
    args = parser.parse_args()
    copilot = BankOpsCopilot.from_json("data/sops.json")
    print(json.dumps(copilot.ask(args.question, args.role).to_dict(), indent=2))
