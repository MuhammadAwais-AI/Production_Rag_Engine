import hashlib
import json
from pathlib import Path

from app.vector_db.vector_store import VectorStore


def main():
    vector_store = VectorStore()

    stored = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for text, metadata in zip(
        stored["documents"], stored["metadatas"]
    ):
        chunk_id = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()[:16]

        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata or {}
        })

    output_path = Path("data/evaluation/chunks.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print(f"Exported {len(chunks)} chunks.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()