import math


def _validate_inputs(retrieved, relevant, k):
    if not isinstance(retrieved, list):
        raise TypeError("retrieved must be a list.")

    if not isinstance(relevant, set):
        raise TypeError("relevant must be a set.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if not all(isinstance(item, str) for item in retrieved):
        raise ValueError("Retrieved IDs must be strings.")

    if not all(isinstance(item, str) for item in relevant):
        raise ValueError("Relevant IDs must be strings.")


def recall_at_k(retrieved, relevant, k=5):
    _validate_inputs(retrieved, relevant, k)

    if not relevant:
        return 0.0

    retrieved_top_k = retrieved[:k]
    relevant_found = set(retrieved_top_k) & relevant

    return len(relevant_found) / len(relevant)


def reciprocal_rank(retrieved, relevant, k=5):
    _validate_inputs(retrieved, relevant, k)

    for rank, document_id in enumerate(retrieved[:k], start=1):
        if document_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k=5):
    _validate_inputs(retrieved, relevant, k)

    if not relevant:
        return 0.0

    dcg = 0.0

    for rank, document_id in enumerate(retrieved[:k], start=1):
        if document_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(retrieved, relevant, k=5):
    return {
        f"recall@{k}": recall_at_k(retrieved, relevant, k),
        f"mrr@{k}": reciprocal_rank(retrieved, relevant, k),
        f"ndcg@{k}": ndcg_at_k(retrieved, relevant, k),
    }