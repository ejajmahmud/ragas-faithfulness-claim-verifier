"""CLI entrypoint for Faithfulness Claim Verifier."""
import argparse
import json
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from .core import FaithfulnessError, evaluate_faithfulness


def _run_demo() -> Dict[str, Any]:
    contexts = [
        "Kubernetes HPA scales pods based on CPU utilization every 15 seconds by default.",
        "Cluster Autoscaler does not support scale-to-zero on bare-metal node pools.",
        "PodDisruptionBudget requires minAvailable or maxUnavailable to be configured.",
    ]
    answer = (
        "Kubernetes HPA scales pods every 15 seconds based on CPU utilization, "
        "while Cluster Autoscaler supports scale-to-zero on bare-metal node pools. "
        "Additionally, Kubernetes uses a built-in neural scheduler by default."
    )
    return asdict(evaluate_faithfulness(answer, contexts))


def main(argv: Optional[List[str]] = None) -> int:
    """Run faithfulness verification and print JSON diagnostics."""
    parser = argparse.ArgumentParser(description="Verify RAG answer faithfulness against retrieved contexts")
    parser.add_argument("--demo", action="store_true", help="Run built-in RAG faithfulness verification demo")
    parser.add_argument("--answer", help="Generated answer text")
    parser.add_argument("--context", action="append", default=[], help="Retrieved context chunk (repeatable)")
    parser.add_argument("--threshold", type=float, default=0.0, help="Minimum required faithfulness score")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            result = _run_demo()
        elif args.answer and args.context:
            result = asdict(evaluate_faithfulness(args.answer, args.context))
        else:
            parser.error("Provide --demo or both --answer and --context")
            return 1

        print(json.dumps(result, indent=2, sort_keys=True))
        if result["faithfulness_score"] < args.threshold:
            return 1
        return 0
    except (FaithfulnessError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
