# RAG Pipeline Evaluation Report

- **Documents Indexed:** 5 | **Chunks:** 34
- **Embedding Model:** `gemini-embedding-001` (3072-dim) | **LLM:** `gemini-3.5-flash-lite`
- **Vector Backend:** `local` (Cosine Similarity, Top-K = 4)

## Summary Metrics
- **Retrieval Hit@4 (in-domain):** 100.0%
- **MRR@4 (in-domain):** 1.000
- **Source Citation Rate:** 100.0%
- **Average Key-Fact Coverage:** 100.0%
- **Out-of-Scope Hallucination Guard Passed:** True

## Per-Question Breakdown
| ID | Expected Source | Hit@4 (Rank) | Top-1 Sim | Cited | Fact Coverage |
|---|---|---|---|---|---|
| Q1 | `01_who_healthy_diet_guidelines.md` | True (#1) | 0.7511 | True | 100% |
| Q2 | `02_malaysia_moh_mdg_2020.md` | True (#1) | 0.7945 | True | 100% |
| Q3 | `03_malaysia_moh_hcl_criteria.md` | True (#1) | 0.8174 | True | 100% |
| Q4 | `04_nutriscore_methodology_and_faq.md` | True (#1) | 0.8029 | True | 100% |
| Q5 | `05_uk_fsa_traffic_light_guide.md` | True (#1) | 0.8102 | True | 100% |
| Q6 (OOS) | None | N/A | 0.5953 | N/A | Refused=True |
