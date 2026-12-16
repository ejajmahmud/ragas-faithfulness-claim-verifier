"""Unit tests for ragas_faithfulness_claim_verifier."""
import io
import json
import unittest
from contextlib import redirect_stdout

from ragas_faithfulness_claim_verifier import (
    FaithfulnessError,
    decompose_claims,
    evaluate_faithfulness,
)
from ragas_faithfulness_claim_verifier.cli import main as cli_main


class TestFaithfulnessClaimVerifier(unittest.TestCase):
    def test_fully_grounded_answer_scores_one(self) -> None:
        contexts = [
            "OpenTelemetry GenAI conventions define gen_ai.usage.input_tokens for prompt token counts.",
            "OTLP exporters serialize span trees into resourceSpans JSON envelopes.",
        ]
        answer = (
            "OpenTelemetry GenAI conventions define gen_ai.usage.input_tokens for prompt token counts, "
            "and OTLP exporters serialize span trees into resourceSpans JSON envelopes."
        )
        report = evaluate_faithfulness(answer, contexts)
        self.assertEqual(report.total_claims, 2)
        self.assertEqual(report.supported_count, 2)
        self.assertEqual(report.faithfulness_score, 1.0)

    def test_detects_numeric_and_negation_contradictions(self) -> None:
        contexts = [
            "The cache TTL is 300 seconds across all worker nodes.",
            "External telemetry is not enabled in airgapped environments.",
        ]
        answer = (
            "The cache TTL is 900 seconds across all worker nodes. "
            "External telemetry is enabled in airgapped environments."
        )
        report = evaluate_faithfulness(answer, contexts)
        self.assertEqual(report.contradicted_count, 2)
        self.assertEqual(report.faithfulness_score, 0.0)

    def test_error_handling_and_decomposition(self) -> None:
        with self.assertRaises(FaithfulnessError):
            decompose_claims("   ")
        with self.assertRaises(FaithfulnessError):
            evaluate_faithfulness("Some claim here.", [])

    def test_cli_demo_returns_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["total_claims"], 3)
        self.assertEqual(data["supported_count"], 1)
        self.assertEqual(data["contradicted_count"], 1)
        self.assertEqual(data["unsupported_count"], 1)
