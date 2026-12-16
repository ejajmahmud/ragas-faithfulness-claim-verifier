"""Faithfulness Claim Verifier: atomic claim decomposition and context entailment scoring."""
from .core import (
    AtomicClaim,
    ClaimVerdict,
    FaithfulnessError,
    FaithfulnessReport,
    decompose_claims,
    evaluate_faithfulness,
    verify_claim_against_contexts,
)

__version__ = "0.1.0"
__all__ = [
    "AtomicClaim",
    "ClaimVerdict",
    "FaithfulnessError",
    "FaithfulnessReport",
    "decompose_claims",
    "evaluate_faithfulness",
    "verify_claim_against_contexts",
]
