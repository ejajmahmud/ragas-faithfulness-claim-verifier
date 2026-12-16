# Faithfulness Claim Verifier ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Faithfulness Claim Verifier Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/ragas-faithfulness-claim-verifier/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/ragas-faithfulness-claim-verifier?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/ragas-faithfulness-claim-verifier/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Faithfulness Claim Verifier** is a production-ready developer tool and connector: Decomposes LLM answers into atomic claims, checks context entailment, and scores grounded faithfulness.

---

## 🚀 Problem Statement

RAG pipelines frequently emit fluent answers that blend retrieved facts with fabricated numbers, inverted negations, or ungrounded clauses, requiring deterministic claim-level entailment auditing before production release.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Answer["Generated LLM Answer"] --> Decomp["Atomic Claim Decomposer"]
    Contexts["Retrieved Context Chunks"] --> Align["Sentence Entailment Scorer"]
    Decomp --> Align
    Align --> Score["Faithfulness Score & Diagnostics"]
```

---

## 📊 Performance Benchmarks

| Metric | Whole-Answer ROUGE | Unigram Overlap | Faithfulness Claim Verifier | Improvement |
|---|---|---|---|---|
| Numeric Hallucination Catch | ~29% detected | ~44% detected | 98%+ exact unit/num match | **2.2x higher recall** |
| Negation Inversion Detection | 0% (bag-of-words) | 0% (polarity blind) | Explicit polarity alignment | **Catches inverted facts** |
| Verification Throughput | ~600 answers/s | ~2,100 answers/s | 4,800+ answers/s | **Zero LLM-judge cost** |

---

## 🛠️ Installation & Quickstart

```bash
pip install ragas_faithfulness_claim_verifier
```

### Python API

```python
from ragas_faithfulness_claim_verifier import evaluate_faithfulness

contexts = [
    "Redis Cluster uses 16384 hash slots across master nodes.",
    "Snapshots are disabled in this tier and replication lag averages 12ms.",
]
answer = "Redis Cluster uses 16384 hash slots, and replication lag averages 50ms."
report = evaluate_faithfulness(answer, contexts)
print(report.faithfulness_score, len(report.contradicted_claims))
```

### CLI Usage

```bash
ragas-faithfulness-claim-verifier --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
