# Additional analysis: LLM-based category assignment (not reported in the paper)

In the paper, the two authors manually assigned the 18 requirements misclassified by all 25
configurations to the six final error categories (Phase 2). As an additional analysis, an LLM
(GPT-6.3 Astra) assigned all 349 analyzed requirements to the same six categories, one request
per requirement. These results are not reported in the paper and are provided for completeness.

| File | Content |
|---|---|
| `RQ3_4_assignment.ipynb` | Notebook that sent the assignment requests (prompt B4 in `prompts/README.md`) |
| `rq3_llm_assignment.csv` | LLM-assigned primary and other categories, with explanations, for the 349 requirements |
| `rq3_llm_vs_authors_18.csv` | LLM category versus the authors' resolved category for the 18 requirements |

Counts and agreement: `python3 analysis/rq3_llm_assignment_additional.py`
(writes `analysis/output/additional_rq3_llm_category_counts.csv`).
