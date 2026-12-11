import json
from pathlib import Path
from statistics import mean

from app.api.dependencies import create_rag_chain
from app.evaluation.metrics import evaluate_retrieval


ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "data" / "processed" / "queries.json"

TOP_K = 5
CANDIDATE_K = 20


def main():
    with open(QUERIES_PATH, "r", encoding="utf-8") as file:
        queries = json.load(file)

    rag_chain = create_rag_chain(allow_missing_llm=True)
    pipeline = rag_chain.retrieval_pipeline

    all_scores = []

    print("\n" + "=" * 65)
    print("             RAG RETRIEVAL EVALUATION REPORT")
    print("=" * 65)

    for index, item in enumerate(queries, start=1):
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])

        results = pipeline.retrieve(
            query=query,
            candidate_k=CANDIDATE_K,
            top_k=TOP_K,
        )

        retrieved_ids = [
            result.get("chunk_id")
            for result in results
            if result.get("chunk_id")
        ]

        scores = evaluate_retrieval(
            retrieved=retrieved_ids,
            relevant=relevant_ids,
            k=TOP_K,
        )
        all_scores.append(scores)

        hits = [chunk_id for chunk_id in retrieved_ids if chunk_id in relevant_ids]
        first_relevant_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(retrieved_ids, start=1)
                if chunk_id in relevant_ids
            ),
            None,
        )

        print("\n" + "-" * 65)
        print(f"QUESTION {index}")
        print("-" * 65)
        print(f"Query: {query}")

        print("\nExpected relevant chunks:")
        for chunk_id in sorted(relevant_ids):
            print(f"  - {chunk_id}")

        print("\nRetrieved ranking:")
        for rank, result in enumerate(results, start=1):
            chunk_id = result.get("chunk_id")
            status = "RELEVANT" if chunk_id in relevant_ids else "NOT RELEVANT"
            text = result.get("text") or result.get("document", {}).get("text", "")

            print(f"\nRank {rank}: {chunk_id}")
            print(f"Status: {status}")
            print(f"Text: {text[:180]}")

        print("\nQuestion metrics:")
        print(f"Recall@5: {scores['recall@5']:.4f}")
        print(f"MRR@5:    {scores['mrr@5']:.4f}")
        print(f"NDCG@5:   {scores['ndcg@5']:.4f}")
        print(f"Relevant hits: {len(hits)}/{len(relevant_ids)}")
        print(
            f"First relevant rank: {first_relevant_rank}"
            if first_relevant_rank is not None
            else "First relevant rank: Not found"
        )

    print("\n" + "=" * 65)
    print("                  AVERAGE RESULTS")
    print("=" * 65)
    print(f"Evaluated queries: {len(all_scores)}")
    print(f"Recall@5: {mean(s['recall@5'] for s in all_scores):.4f}")
    print(f"MRR@5:    {mean(s['mrr@5'] for s in all_scores):.4f}")
    print(f"NDCG@5:   {mean(s['ndcg@5'] for s in all_scores):.4f}")

    weak_questions = [
        index
        for index, scores in enumerate(all_scores, start=1)
        if scores["mrr@5"] < 1.0 or scores["ndcg@5"] < 1.0
    ]

    print("\nQuestions needing ranking improvement:")
    if weak_questions:
        for question_number in weak_questions:
            print(f"  - Question {question_number}")
    else:
        print("  None. All questions have perfect ranking.")

    print("\nEvaluation completed successfully.")
    print("=" * 65)


if __name__ == "__main__":
    main()
