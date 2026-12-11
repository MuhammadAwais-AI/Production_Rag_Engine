from app.vector_db.vector_store import VectorStore

vector_store = VectorStore()

stored = vector_store.collection.get(
    include=["metadatas"]
)

print("\nTOTAL CHUNKS:", len(stored["ids"]))
print("\nFIRST 20 STORED CHUNK IDs:\n")

for chunk_id, metadata in zip(
    stored["ids"],
    stored["metadatas"]
):
    print("ID:", chunk_id)
    print("SOURCE:", metadata.get("source", "Unknown"))
    print("-" * 40)

print("\nID inspection completed.")