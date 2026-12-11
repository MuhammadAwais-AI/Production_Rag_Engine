from app.vector_db.vector_store import VectorStore

vector_store = VectorStore()

results = vector_store.collection.get(
    include=["documents", "metadatas"]
)

for chunk_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print("\n" + "=" * 70)
    print("ID:", chunk_id)
    print("SOURCE:", metadata.get("source", "Unknown"))
    print("TEXT:", document[:500])