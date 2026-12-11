from app.embedding.embeddings import EmbeddingGenerator
from app.vector_db.vector_store import VectorStore


def main():

    embedding_generator = EmbeddingGenerator()

    vector_store = VectorStore(
        collection_name="rag_documents",
        persist_directory="data/chroma"
    )

    query = input("Enter your question: ")

    query_embedding = embedding_generator.generate_query_embedding(
        query
    )

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=5
    )

    print("\n========== RETRIEVAL RESULTS ==========")

    for i, document in enumerate(results["documents"][0], start=1):

        metadata = results["metadatas"][0][i - 1]
        distance = results["distances"][0][i - 1]

        print(f"\nResult {i}")
        print("Source:", metadata.get("source", "Unknown"))
        print("Distance:", distance)
        print("Text:", document[:500])

    if not results["documents"][0]:
        print("No relevant documents found.")

    print("\n=======================================")


if __name__ == "__main__":
    main()