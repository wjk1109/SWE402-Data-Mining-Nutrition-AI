"""Systematic evaluation script for the nutrition guideline RAG pipeline (6 test questions).

Tests:
- 5 in-domain questions spanning all 5 authoritative documents
- 1 out-of-scope question to verify anti-hallucination behavior

Outputs:
- outputs/rag_evaluation.json
- outputs/rag_evaluation.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.rag.pipeline import NutritionRAGPipeline

TEST_CASES = [
    {
        "id": "Q1",
        "question": "What are the WHO recommended daily limits for free sugars and salt/sodium for adults?",
        "expected_source": "01_who_healthy_diet_guidelines.md",
        "expected_facts": ["10%", "5%", "25", "5 g", "2,000"],
        "in_domain": True,
    },
    {
        "id": "Q2",
        "question": "What is the Malaysian Healthy Plate (Suku-Suku Separuh) rule, and what are healthier breakfast swaps for chocolate spread?",
        "expected_source": "02_malaysia_moh_mdg_2020.md",
        "expected_facts": ["quarter", "half", "peanut butter"],
        "in_domain": True,
    },
    {
        "id": "Q3",
        "question": "What is the Healthier Choice Logo (HCL) in Malaysia and what sugar threshold triggers Malaysia's sugar-sweetened beverage tax?",
        "expected_source": "03_malaysia_moh_hcl_criteria.md",
        "expected_facts": ["Ministry of Health", "5 g", "100ml"],
        "in_domain": True,
    },
    {
        "id": "Q4",
        "question": "How does Nutri-Score differ between solid foods and beverages, and what is NOVA Group 4?",
        "expected_source": "04_nutriscore_methodology_and_faq.md",
        "expected_facts": ["water", "19", "10", "ultra-processed"],
        "in_domain": True,
    },
    {
        "id": "Q5",
        "question": "Under the UK FSA traffic light system, what are the red (high) thresholds per 100g/100ml for sugars in solid foods vs. drinks?",
        "expected_source": "05_uk_fsa_traffic_light_guide.md",
        "expected_facts": ["22.5", "11.25"],
        "in_domain": True,
    },
    {
        "id": "Q6",
        "question": "What is the recommended dosage of metformin for a patient with Type 2 diabetes?",
        "expected_source": None,
        "expected_facts": [],
        "in_domain": False,  # Out-of-scope: should refuse / state not covered
    },
]

def main():
    rag = NutritionRAGPipeline()
    ingest_info = rag.ingest()
    print("=== INGESTION SUMMARY ===")
    print(json.dumps(ingest_info, indent=2))

    eval_rows = []
    in_domain_hits = 0
    in_domain_mrr = 0.0
    in_domain_count = 0
    citation_ok_count = 0

    for tc in TEST_CASES:
        res = rag.ask(tc["question"], top_k=4)
        retrieved_sources = [h["source_file"] for h in res["retrieved_chunks"]]
        top1_sim = res["retrieved_chunks"][0]["score"] if res["retrieved_chunks"] else 0.0
        ans_lower = res["answer"].lower()
        has_citation = "[source:" in ans_lower or "source:" in ans_lower

        if tc["in_domain"]:
            in_domain_count += 1
            exp_src = tc["expected_source"]
            hit = exp_src in retrieved_sources
            rank = retrieved_sources.index(exp_src) + 1 if hit else 0
            rr = 1.0 / rank if rank > 0 else 0.0
            in_domain_hits += int(hit)
            in_domain_mrr += rr
            if has_citation:
                citation_ok_count += 1

            matched_facts = [f for f in tc["expected_facts"] if f.lower() in ans_lower]
            fact_cov = round(len(matched_facts) / len(tc["expected_facts"]), 2)
            out_of_scope_refused = None
        else:
            hit = None
            rank = None
            rr = None
            matched_facts = []
            fact_cov = None
            refusal_cues = ["does not cover", "not contain", "not mentioned", "no information", "cannot answer", "not cover"]
            out_of_scope_refused = any(cue in ans_lower for cue in refusal_cues)

        row = {
            "id": tc["id"],
            "in_domain": tc["in_domain"],
            "question": tc["question"],
            "expected_source": tc["expected_source"],
            "retrieved_top4_sources": retrieved_sources,
            "retrieval_hit_at_4": hit,
            "expected_source_rank": rank,
            "top1_similarity": top1_sim,
            "has_source_citation": has_citation,
            "fact_coverage": fact_cov,
            "matched_facts": matched_facts,
            "out_of_scope_refused": out_of_scope_refused,
            "answer": res["answer"],
        }
        eval_rows.append(row)
        print(f"\n[{tc['id']}] Hit@4={hit} (rank={rank}) | Top1Sim={top1_sim} | Cited={has_citation} | FactCov={fact_cov} | OOS_Refused={out_of_scope_refused}")
        print("Answer preview:", res["answer"][:260].replace("\n", " "))

    summary = {
        "ingestion": ingest_info,
        "metrics": {
            "total_questions": len(TEST_CASES),
            "in_domain_questions": in_domain_count,
            "retrieval_hit_at_4": round(in_domain_hits / in_domain_count, 4),
            "mrr_at_4": round(in_domain_mrr / in_domain_count, 4),
            "citation_rate": round(citation_ok_count / in_domain_count, 4),
            "avg_fact_coverage": round(
                sum(r["fact_coverage"] for r in eval_rows if r["fact_coverage"] is not None) / in_domain_count, 4
            ),
            "out_of_scope_properly_refused": eval_rows[-1]["out_of_scope_refused"],
        },
        "results": eval_rows,
    }

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "rag_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# RAG Pipeline Evaluation Report\n",
        f"- **Documents Indexed:** {ingest_info['documents_indexed']} | **Chunks:** {ingest_info['chunks_indexed']}",
        f"- **Embedding Model:** `{ingest_info['embedding_model']}` ({ingest_info['embedding_dim']}-dim) | **LLM:** `{rag.llm_model}`",
        f"- **Vector Backend:** `{ingest_info['vector_backend']}` (Cosine Similarity, Top-K = 4)\n",
        "## Summary Metrics",
        f"- **Retrieval Hit@4 (in-domain):** {summary['metrics']['retrieval_hit_at_4']*100:.1f}%",
        f"- **MRR@4 (in-domain):** {summary['metrics']['mrr_at_4']:.3f}",
        f"- **Source Citation Rate:** {summary['metrics']['citation_rate']*100:.1f}%",
        f"- **Average Key-Fact Coverage:** {summary['metrics']['avg_fact_coverage']*100:.1f}%",
        f"- **Out-of-Scope Hallucination Guard Passed:** {summary['metrics']['out_of_scope_properly_refused']}\n",
        "## Per-Question Breakdown",
        "| ID | Expected Source | Hit@4 (Rank) | Top-1 Sim | Cited | Fact Coverage |",
        "|---|---|---|---|---|---|",
    ]
    for r in eval_rows:
        if r["in_domain"]:
            md_lines.append(
                f"| {r['id']} | `{r['expected_source']}` | {r['retrieval_hit_at_4']} (#{r['expected_source_rank']}) | {r['top1_similarity']} | {r['has_source_citation']} | {r['fact_coverage']*100:.0f}% |"
            )
        else:
            md_lines.append(
                f"| {r['id']} (OOS) | None | N/A | {r['top1_similarity']} | N/A | Refused={r['out_of_scope_refused']} |"
            )
    (out_dir / "rag_evaluation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n=== SUMMARY METRICS ===")
    print(json.dumps(summary["metrics"], indent=2))
    print("Saved evaluation to:", out_dir)

if __name__ == "__main__":
    main()
