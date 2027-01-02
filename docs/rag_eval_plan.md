# RAG Pipeline Evaluation Plan

This plan defines the production-grade evaluation suite for `src/rag/retriever.py` (`pgvector` + `BM25Okapi` + RRF + `BAAI/bge-reranker-base`) and its integration with the `0.60` escalation gate in `src/agent/graph.py`.

---

## 1. Golden Evaluation Dataset (`eval/golden_dataset.json`)

Each evaluation item represents a real support query with known ground truth:

```json
[
  {
    "id": "outlook_0x80042108",
    "query": "My Outlook is not receiving emails, it shows error codes: 0x80042108",
    "category": "exact_error_code",
    "expected_rel_paths": ["outlook/error_0x80042108.md"],
    "should_escalate": false
  },
  {
    "id": "teams_paraphrase",
    "query": "Teams won't let me log in because it says the server name couldn't be resolved",
    "category": "semantic_paraphrase",
    "expected_rel_paths": ["teams/error_0xCAA82EE7.md"],
    "should_escalate": false
  },
  {
    "id": "out_of_scope_printer",
    "query": "The 4th floor Canon printer is jammed on tray 2",
    "category": "out_of_scope",
    "expected_rel_paths": [],
    "should_escalate": true
  }
]
```

- **ID Mapping:** Each `rel_path` in `expected_rel_paths` is converted to the exact `kb_chunks.id` using the same deterministic formula as `src/rag/ingest.py`:
  `uuid.uuid5(uuid.NAMESPACE_URL, rel_path)`
- **Coverage:** Include (1) exact error codes, (2) paraphrased user symptoms, and (3) out-of-scope / unanswerable queries.

---

## 2. Metrics & Exact Calculation Formulas

All retrieval metrics are computed on **answerable queries** (`should_escalate == false`) at `k = 4` (matching `RAGConfig.final_top_k`) and optionally at `k = 20` pre-rerank (`rerank_top_n`) to compare RRF vs. Cross-Encoder reranking.

Let:
- $R_k(q) = [c_1, c_2, \dots, c_k]$ be the ordered list of top-$k$ retrieved chunk IDs for query $q$.
- $G(q)$ be the set of expected relevant chunk IDs for query $q$.

### A. Retrieval Quality Metrics

1. **Precision@k (`P@k`)**
   $$\text{Precision}@k(q) = \frac{|R_k(q) \cap G(q)|}{k}$$
   - *Interpretation note:* Because each Markdown file is currently ingested as 1 chunk in `kb_chunks`, when $|G(q)| = 1$ and $k = 4$, the maximum possible `P@4` is $1/4 = 0.25$.

2. **Recall@k (`R@k`)**
   $$\text{Recall}@k(q) = \frac{|R_k(q) \cap G(q)|}{|G(q)|}$$
   - Measures the fraction of expected KB docs that successfully appear in the top-$k$ results passed to the LLM.

3. **Hit Rate@k (Success@k)**
   $$\text{Hit}@k(q) = \begin{cases} 1 & \text{if } R_k(q) \cap G(q) \neq \emptyset \\ 0 & \text{otherwise} \end{cases}$$
   - Averaged over all answerable queries; tells us what % of queries surfaced at least one right doc.

4. **Mean Reciprocal Rank (`MRR@k`)**
   $$\text{MRR}@k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$
   - Where $\text{rank}_q \in \{1, \dots, k\}$ is the 1-indexed position of the **first** relevant chunk in $R_k(q)$ (or $0$ if none is in the top-$k$). Measures whether the right doc is ranked #1 vs. #4.

5. **nDCG@k (Normalized Discounted Cumulative Gain)**
   $$\text{DCG}@k(q) = \sum_{i=1}^{k} \frac{\mathbb{I}[c_i \in G(q)]}{\log_2(i + 1)}, \qquad \text{nDCG}@k(q) = \frac{\text{DCG}@k(q)}{\text{IDCG}@k(q)}$$
   - Where $\text{IDCG}@k(q) = \sum_{i=1}^{\min(k, |G(q)|)} \frac{1}{\log_2(i + 1)}$ is the ideal DCG. Rewards ranking relevant docs at the very top.

### B. `0.60` Escalation Gate Calibration Metrics

Evaluated across **all queries** (both `should_escalate == false` and `should_escalate == true`).
Predicted escalation is `top_score < 0.60` (matching `troubleshoot_agent_node` in `src/agent/graph.py`):

- **TP:** `should_escalate=True` and `top_score < 0.60` (correctly escalated out-of-scope query)
- **FP:** `should_escalate=False` and `top_score < 0.60` (false escalation—KB had the answer)
- **FN:** `should_escalate=True` and `top_score >= 0.60` (missed escalation—risk of hallucination)
- **TN:** `should_escalate=False` and `top_score >= 0.60` (correctly answered from KB)

From these counts we compute:
- **Escalation Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$
- **Escalation Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}}$
- **Escalation F1:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **Score Separation:** Mean `top_score` on answerable queries vs. mean `top_score` on out-of-scope queries (to verify `0.60` sits cleanly in the gap).

### C. Operational Latency

- **Latency (`p50`, `p95` in ms):** End-to-end `search_indexed_kb` execution time per query.

---

## 3. Planned Implementation (Pending Approval)

1. Expose a structured helper in `src/rag/retriever.py` (e.g. `retrieve_chunks(query, config) -> list[RetrievedChunk]`) so the evaluator can inspect ranked `chunk_id`s and `calibrated_score`s directly without parsing formatted text.
2. Add `eval/golden_dataset.json` (initial starter cases + easy to expand from your `kb/` files).
3. Add `src/rag/evaluate.py` runnable via `python -m src.rag.evaluate`, printing a summary table (overall + per-category) and failing with a non-zero exit code if thresholds (e.g. `Recall@4`, `MRR@4`, `Escalation F1`) drop below target.
