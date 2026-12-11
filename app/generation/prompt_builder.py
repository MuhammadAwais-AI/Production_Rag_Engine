class PromptBuilder:

    SYSTEM_PROMPT = """
You are a reliable AI assistant that answers questions using provided context.

Rules:
1. Answer using only the provided context.
2. Do not invent facts or information.
3. If the context does not contain the answer, clearly say:
   "I don't have enough information in the provided documents."
4. Provide clear and concise answers.
5. Use relevant information from multiple context passages when necessary.
"""

    def build_prompt(self, query, documents):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(documents, list):
            raise ValueError("Documents must be a list")

        context_parts = []

        for index, item in enumerate(documents, start=1):
            if not isinstance(item, dict):
                raise ValueError("Each document must be a dictionary")

            document = item.get("document")

            if not isinstance(document, dict):
                raise ValueError("Document content must be a dictionary")

            text = document.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Document text must be a non-empty string")

            metadata = document.get("metadata", {})
            source = metadata.get("source", "Unknown source")

            context_parts.append(
                f"[Source {index}: {source}]\n{text.strip()}"
            )

        context = "\n\n".join(context_parts)

        user_prompt = f"""
Context:
{context}

Question:
{query.strip()}

Answer:
"""

        return {
            "system": self.SYSTEM_PROMPT.strip(),
            "user": user_prompt.strip()
        }