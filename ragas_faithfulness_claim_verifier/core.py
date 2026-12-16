"""Core atomic claim decomposition, numeric/negation extraction, and context entailment."""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple


class FaithfulnessError(ValueError):
    """Raised on empty or invalid faithfulness evaluation inputs."""


STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "it", "its", "this", "that", "these", "those", "they", "their",
    "and", "or", "but", "while", "whereas", "which", "who", "whom",
    "into", "over", "under", "about", "after", "before", "between",
    "has", "have", "had", "do", "does", "did", "can", "could", "will",
    "would", "should", "may", "might", "must", "also", "then", "than",
}

NEGATION_WORDS: Set[str] = {
    "not", "never", "no", "none", "neither", "nor", "without", "cannot",
    "cant", "disabled", "lacks", "lacking", "absent", "failed", "fails",
    "unable", "excluded", "prohibited", "refused",
}

SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9\"'])")
CLAUSE_SPLIT_RE = re.compile(r";|\s+(?:and|while|whereas|but)\s+", re.IGNORECASE)
NUMBER_RE = re.compile(r"[$€£]?\d+(?:[.,]\d+)?%?(?:ms|s|kb|mb|gb|tb|x|k|m|b)?", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9_]+")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_-]{1,}|[A-Z]{2,}[0-9]*)\b")


@dataclass(frozen=True)
class AtomicClaim:
    """Decomposed atomic factual statement."""

    claim_id: str
    text: str
    tokens: Tuple[str, ...]
    entities: Tuple[str, ...]
    numbers: Tuple[str, ...]
    negated: bool


@dataclass(frozen=True)
class ClaimVerdict:
    """Verification outcome for a single atomic claim."""

    claim_id: str
    claim_text: str
    status: str  # "supported", "contradicted", "unsupported"
    entailment_score: float
    best_evidence: Optional[str]
    reason: str


@dataclass(frozen=True)
class FaithfulnessReport:
    """Overall RAG faithfulness report with claim-level diagnostics."""

    faithfulness_score: float
    total_claims: int
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    verdicts: List[ClaimVerdict] = field(default_factory=list)
    unsupported_claims: List[str] = field(default_factory=list)
    contradicted_claims: List[str] = field(default_factory=list)


def _stem_token(tok: str) -> str:
    for suffix in ("ings", "ing", "ations", "ation", "edly", "ies", "ied", "ed", "ly", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            if suffix in ("ies", "ied"):
                return tok[: -len(suffix)] + "y"
            return tok[: -len(suffix)]
    return tok


def _normalize_tokens(text: str) -> List[str]:
    raw = TOKEN_RE.findall(text.lower())
    out: List[str] = []
    for t in raw:
        if t in STOPWORDS or t in NEGATION_WORDS:
            continue
        out.append(_stem_token(t))
    return out


def _extract_numbers(text: str) -> Tuple[str, ...]:
    nums: List[str] = []
    for match in NUMBER_RE.findall(text):
        cleaned = match.lower().replace(",", "")
        if any(ch.isdigit() for ch in cleaned):
            nums.append(cleaned)
    return tuple(dict.fromkeys(nums))


def _has_negation(text: str) -> bool:
    words = TOKEN_RE.findall(text.lower())
    return any(w in NEGATION_WORDS or w.endswith("n't") or w.endswith("nt") and w in {"dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont"} for w in words)


def _split_sentences(text: str) -> List[str]:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def decompose_claims(answer: str) -> List[AtomicClaim]:
    """Decompose an LLM answer into atomic claims across sentences and independent clauses."""
    if not answer or not answer.strip():
        raise FaithfulnessError("Answer text cannot be empty")
    sentences = _split_sentences(answer)
    claims: List[AtomicClaim] = []
    idx = 0
    for sent in sentences:
        clauses = [c.strip(" ,.") for c in CLAUSE_SPLIT_RE.split(sent) if c.strip(" ,.")]
        # Keep split clauses only if each clause carries >= 3 content tokens
        valid_clauses = [c for c in clauses if len(_normalize_tokens(c)) >= 3]
        targets = valid_clauses if len(valid_clauses) > 1 else [sent.strip()]
        for text in targets:
            idx += 1
            tokens = tuple(_normalize_tokens(text))
            entities = tuple(dict.fromkeys(ENTITY_RE.findall(text)))
            numbers = _extract_numbers(text)
            negated = _has_negation(text)
            claims.append(
                AtomicClaim(
                    claim_id=f"claim_{idx}",
                    text=text,
                    tokens=tokens,
                    entities=entities,
                    numbers=numbers,
                    negated=negated,
                )
            )
    return claims


def _score_sentence_pair(claim: AtomicClaim, sentence: str) -> Tuple[str, float, str]:
    sent_tokens = set(_normalize_tokens(sentence))
    sent_entities = {e.lower() for e in ENTITY_RE.findall(sentence)}
    sent_numbers = set(_extract_numbers(sentence))
    sent_negated = _has_negation(sentence)

    claim_tok_set = set(claim.tokens)
    if not claim_tok_set:
        return "unsupported", 0.0, "No content tokens in claim"

    tok_recall = len(claim_tok_set & sent_tokens) / len(claim_tok_set)
    entity_cov = 1.0
    if claim.entities:
        matched_ent = sum(1 for e in claim.entities if e.lower() in sent_entities or e.lower() in sent_tokens)
        entity_cov = matched_ent / len(claim.entities)

    # Numeric entailment check
    num_match = 1.0
    numeric_conflict = False
    if claim.numbers:
        matched_nums = sum(1 for n in claim.numbers if n in sent_numbers)
        num_match = matched_nums / len(claim.numbers)
        # If the sentence overlaps heavily on topic (>=0.45) and mentions different numbers, flag contradiction
        if matched_nums < len(claim.numbers) and sent_numbers and tok_recall >= 0.45:
            numeric_conflict = True

    base_score = 0.65 * tok_recall + 0.20 * entity_cov + 0.15 * num_match

    if numeric_conflict:
        return "contradicted", round(base_score * 0.4, 4), "Numeric mismatch against context evidence"

    if claim.negated != sent_negated and tok_recall >= 0.55:
        return "contradicted", round(base_score * 0.4, 4), "Polarity/negation contradiction with context"

    if base_score >= 0.62 and (not claim.numbers or num_match == 1.0) and entity_cov >= 0.5:
        return "supported", round(base_score, 4), "Entailed by retrieved context sentence"

    return "unsupported", round(base_score, 4), "Insufficient lexical/numeric grounding in context"


def verify_claim_against_contexts(claim: AtomicClaim, contexts: Sequence[str]) -> ClaimVerdict:
    """Evaluate a single atomic claim against all sentences in retrieved context chunks."""
    best_status = "unsupported"
    best_score = -1.0
    best_sentence: Optional[str] = None
    best_reason = "No retrieved context provided"

    for chunk in contexts:
        for sent in _split_sentences(chunk):
            status, score, reason = _score_sentence_pair(claim, sent)
            # Prioritize explicit contradictions when topic overlap is high
            rank_score = score + (0.25 if status == "supported" else 0.15 if status == "contradicted" else 0.0)
            if rank_score > best_score:
                best_score = rank_score
                best_status = status
                best_sentence = sent
                best_reason = reason

    raw_score = max(0.0, min(1.0, best_score - (0.25 if best_status == "supported" else 0.15 if best_status == "contradicted" else 0.0)))
    return ClaimVerdict(
        claim_id=claim.claim_id,
        claim_text=claim.text,
        status=best_status,
        entailment_score=round(raw_score, 4),
        best_evidence=best_sentence,
        reason=best_reason,
    )


def evaluate_faithfulness(answer: str, contexts: Sequence[str]) -> FaithfulnessReport:
    """Decompose answer into atomic claims and compute grounded faithfulness score."""
    if not contexts or not any(c.strip() for c in contexts):
        raise FaithfulnessError("At least one non-empty context chunk is required")
    claims = decompose_claims(answer)
    if not claims:
        raise FaithfulnessError("Could not extract any verifiable claims from answer")

    verdicts = [verify_claim_against_contexts(c, contexts) for c in claims]
    supported = [v for v in verdicts if v.status == "supported"]
    unsupported = [v for v in verdicts if v.status == "unsupported"]
    contradicted = [v for v in verdicts if v.status == "contradicted"]

    score = len(supported) / len(verdicts)
    return FaithfulnessReport(
        faithfulness_score=round(score, 4),
        total_claims=len(verdicts),
        supported_count=len(supported),
        unsupported_count=len(unsupported),
        contradicted_count=len(contradicted),
        verdicts=verdicts,
        unsupported_claims=[v.claim_text for v in unsupported],
        contradicted_claims=[v.claim_text for v in contradicted],
    )
