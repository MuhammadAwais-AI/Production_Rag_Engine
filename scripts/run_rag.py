from app.api.dependencies import create_rag_chain


def main():
    print("\nInitializing RAG system...")
    rag = create_rag_chain()
    print("\nRAG system is ready.")

    while True:
        query = input("\nAsk a question (or type 'exit'): ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Shutting down.")
            break

        if not query:
            print("Please enter a question.")
            continue

        try:
            result = rag.run(query=query, candidate_k=20, top_k=5)

            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)
            print(result["answer"])

            print("\nSOURCES")
            for citation in result.get("citations", []):
                loc = []
                if citation.get("page") is not None:
                    loc.append(f"page {citation['page']}")
                if citation.get("section"):
                    loc.append(f"section '{citation['section']}'")
                if citation.get("chunk_index") is not None:
                    loc.append(f"chunk {citation['chunk_index']}")
                loc_str = f" ({', '.join(loc)})" if loc else ""
                print(f"- {citation['source']}{loc_str}")

        except Exception as error:
            print(f"\nRequest failed: {error}")


if __name__ == "__main__":
    main()
