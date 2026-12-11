import numpy as np

from app.embedding.embeddings import EmbeddingGenerator
from app.vector_db.vector_store import VectorStore
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker


def main():

    print("\n========== INITIALIZATION ==========")

    # 1. Connect to existing ChromaDB
    vector_store = VectorStore(
        collection_name="rag_documents",
        persist_directory="data/chroma"
    )

    count = vector_store.count()

    print("Indexed chunks:", count)

    if count == 0:
        print("No indexed documents found.")
        return

    # 2. Load all indexed documents for BM25
    stored_data = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for text, metadata in zip(
        stored_data["documents"],
        stored_data["metadatas"]
    ):
        if text and text.strip():
            documents.append({
                "text": text,
                "metadata": metadata or {}
            })

    print("BM25 documents loaded:", len(documents))

    # 3. Initialize embedding generator
    embedding_generator = EmbeddingGenerator()

    # 4. Initialize hybrid retriever
    hybrid_retriever = HybridRetriever(
        documents=documents,
        vector_store=vector_store,
        embedding_generator=embedding_generator
    )

    # 5. Initialize cross-encoder reranker
    reranker = Reranker()

    print("\n========== RETRIEVAL ==========")

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    # Retrieve more candidates before reranking
    candidates = hybrid_retriever.retrieve(
        query=query,
        top_k=10
    )

    print("\nHybrid candidates:", len(candidates))

    # 6. Rerank candidates
    results = reranker.rerank(
        query=query,
        documents=candidates,
        top_k=5
    )

    # 7. Display final results
    print("\n========== RERANKED RESULTS ==========")

    for i, result in enumerate(results, start=1):

        document = result["document"]
        metadata = document.get("metadata", {})

        print(f"\nResult {i}")
        print("Source:", metadata.get("source", "Unknown"))
        print("RRF Score:", result["score"])
        print("Rerank Score:", result["rerank_score"])
        print("Retrieval methods:", result["retrieval_sources"])
        print("Text:", document["text"][:500])

    print("\n======================================")
    print("Hybrid retrieval and reranking completed.")


if __name__ == "__main__":
    main()