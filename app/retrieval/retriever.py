class Retriever:

    def __init__(self, vector_store=None, embedding_generator=None):

        if vector_store is None:
            from app.vector_db.vector_store import VectorStore
            vector_store = VectorStore()

        if embedding_generator is None:
            from app.embedding.embeddings import EmbeddingGenerator
            embedding_generator = EmbeddingGenerator()

        self.vector_store = vector_store
        self.embedding_generator = embedding_generator

    def retrieve(self, query: str, top_k: int = 5):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_embedding = (
            self.embedding_generator.generate_query_embedding(query)
        )

        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )