import json
from pathlib import Path

from app.vector_db.vector_store import VectorStore


def main():
    vector_store = VectorStore()

    results = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    catalog = []

    for chunk_id, document, metadata in zip(
        results["ids"],
        results["documents"],
        results["metadatas"]
    ):
        catalog.append({
            "chunk_id": chunk_id,
            "source": metadata.get("source", "Unknown"),
            "text": document
        })

    output_path = Path("data/processed/chunk_catalog.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(catalog, file, indent=4, ensure_ascii=False)

    print(f"Exported {len(catalog)} chunks.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()