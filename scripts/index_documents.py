import argparse
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.embedding.embeddings import EmbeddingGenerator
from app.ingestion.pipeline import ingest_file
from app.vector_db.vector_store import VectorStore


def backup_chroma_directory(persist_dir: Path, backup_root: Path) -> Path | None:
    """Create a timestamped backup of an existing ChromaDB directory."""
    if not persist_dir.exists() or not any(persist_dir.iterdir()):
        return None

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = backup_root / f"chroma_backup_{timestamp}"
    backup_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(persist_dir, backup_path)
    return backup_path


def main():
    parser = argparse.ArgumentParser(description="Index documents into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Back up existing ChromaDB and rebuild the collection cleanly.",
    )
    parser.add_argument(
        "--include-uploads",
        action="store_true",
        help="Also scan data/raw/uploads when indexing.",
    )
    args = parser.parse_args()

    settings = get_settings()
    raw_dir = Path("data/raw")
    uploads_dir = Path(settings.upload_dir).resolve()
    persist_dir = Path(settings.chroma_persist_dir)

    if not raw_dir.exists():
        raise FileNotFoundError("data/raw directory does not exist")

    files = []
    for file in sorted(raw_dir.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in {".pdf", ".docx"}:
            continue
        if not args.include_uploads and uploads_dir in file.resolve().parents:
            continue
        files.append(file)

    if not files:
        print("No PDF or DOCX documents found.")
        return

    if args.rebuild:
        print("\n========== BACKUP & MIGRATION ==========")
        backup_path = backup_chroma_directory(persist_dir, Path("data/backups"))
        if backup_path is not None:
            print(f"Backed up existing ChromaDB to: {backup_path}")
        vector_store = VectorStore(
            collection_name=settings.chroma_collection_name,
            persist_directory=str(persist_dir),
        )
        try:
            vector_store.client.delete_collection(settings.chroma_collection_name)
        except Exception:
            pass
        vector_store = VectorStore(
            collection_name=settings.chroma_collection_name,
            persist_directory=str(persist_dir),
        )
    else:
        vector_store = VectorStore(
            collection_name=settings.chroma_collection_name,
            persist_directory=str(persist_dir),
        )

    print("\n========== DOCUMENT INGESTION ==========")
    embedding_generator = EmbeddingGenerator(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )

    seen_hashes: set[str] = set()
    total_added = 0

    for file in files:
        file_hash = hashlib.sha256(file.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            print(f"\nSkipping duplicate file in scan: {file.name}")
            continue

        existing = vector_store.find_source_by_hash(file_hash)
        if existing and not args.rebuild:
            print(f"\nSkipping already-indexed file: {file.name} (matches {existing})")
            seen_hashes.add(file_hash)
            continue

        print(f"\nProcessing: {file.name}")
        chunks = ingest_file(
            file_path=str(file),
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            source_name=file.name,
        )

        if not chunks:
            print(f"No extractable text in {file.name}; skipping.")
            continue

        for chunk in chunks:
            meta = dict(chunk.get("metadata") or {})
            meta["file_hash"] = file_hash
            chunk["metadata"] = meta

        texts = [chunk["text"] for chunk in chunks]
        embeddings = np.asarray(
            embedding_generator.generate_embeddings(texts),
            dtype=np.float32,
        )

        vector_store.replace_document(file.name, chunks, embeddings)
        seen_hashes.add(file_hash)
        total_added += len(chunks)
        print(f"Indexed {len(chunks)} chunks from {file.name}")

    print("\n========== INDEX VERIFICATION ==========")
    print("Chunks added/updated:", total_added)
    print("Total indexed chunks:", vector_store.count())
    print("Total unique documents:", vector_store.document_count())
    print("\nIndexing completed successfully!")


if __name__ == "__main__":
    main()
