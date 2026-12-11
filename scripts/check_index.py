from pathlib import Path

from app.vector_db.vector_store import VectorStore


# Check available PDF and DOCX files
raw_dir = Path("data/raw")

files = [
    file
    for file in raw_dir.rglob("*")
    if file.is_file()
    and file.suffix.lower() in [".pdf", ".docx"]
]

print("\n========== DOCUMENT CHECK ==========")

if files:
    for file in files:
        print("Found:", file)
else:
    print("No PDF or DOCX files found in data/raw")

# Check ChromaDB
print("\n========== CHROMADB CHECK ==========")

vector_store = VectorStore(
    collection_name="rag_documents",
    persist_directory="data/chroma"
)

print("Stored document count:", vector_store.count())

print("\n====================================")