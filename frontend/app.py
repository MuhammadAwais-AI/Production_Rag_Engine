import streamlit as st
import requests

from urllib.parse import quote

# -----------------------------
# CONFIGURATION
# -----------------------------

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Ask My Docs | Production RAG",
    page_icon="📚",
    layout="wide"
)

# -----------------------------
# SESSION STATE
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# API FUNCTIONS
# -----------------------------

def get_documents():
    try:
        response = requests.get(
            f"{API_URL}/documents",
            timeout=30
        )
        response.raise_for_status()

        data = response.json()

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return data.get("documents", [])

        return []

    except requests.RequestException as e:
        st.error(f"Could not fetch documents: {e}")
        return []


def upload_document(uploaded_file):
    try:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
            )
        }

        response = requests.post(
            f"{API_URL}/upload",
            files=files,
            params={"replace": False},
            timeout=180
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as e:
        st.error(f"Upload failed: {e}")
        return None


def ask_question(query):
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"query": query},
            timeout=180
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as e:
        st.error(f"Question failed: {e}")
        return None


def delete_document(source):
    try:
        encoded_source = quote(source, safe="")

        response = requests.delete(
            f"{API_URL}/documents/{encoded_source}",
            timeout=60
        )

        response.raise_for_status()
        return True

    except requests.RequestException as e:
        st.error(f"Deletion failed: {e}")
        return False


# -----------------------------
# HEADER
# -----------------------------

st.title("📚 Ask My Docs")

st.caption(
    "Production RAG Engine | "
    "AI-powered document question answering"
)

st.divider()

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.header("📁 Document Management")

    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx"]
    )

    if st.button(
        "Upload Document",
        use_container_width=True
    ):

        if uploaded_file is None:
            st.warning("Please select a document.")

        else:
            with st.spinner("Uploading and indexing..."):

                result = upload_document(uploaded_file)

            if result:
                st.success("Document uploaded successfully!")
                st.json(result)
                st.rerun()

    st.divider()

    st.subheader("Your Documents")

    documents = get_documents()

    if documents:

        for document in documents:

            if isinstance(document, dict):
                source = (
                    document.get("source")
                    or document.get("filename")
                    or document.get("name")
                )
            else:
                source = document

            if not source:
                continue

            st.write(f"📄 {source}")

            if st.button(
                "Delete",
                key=f"delete_{source}"
            ):

                if delete_document(source):
                    st.success("Document deleted.")
                    st.rerun()

    else:
        st.info("No documents found.")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# -----------------------------
# MAIN CHAT INTERFACE
# -----------------------------

st.subheader("💬 Ask Questions About Your Documents")

# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("citations"):
            with st.expander("View Sources and Citations"):
                st.json(message["citations"])


# User input

query = st.chat_input(
    "Ask something about your documents..."
)

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            result = ask_question(query)

        if result:

            answer = result.get(
                "answer",
                "No answer returned."
            )

            citations = result.get("citations", [])

            st.markdown(answer)

            if citations:

                with st.expander("📖 Sources and Citations"):

                    for citation in citations:

                        if isinstance(citation, dict):

                            st.markdown(
                                f"*Source:* {citation.get('source', 'Unknown')}"
                            )

                            st.markdown(
                                f"*Section:* {citation.get('section', 'N/A')}"
                            )

                            st.markdown(
                                f"*Chunk:* {citation.get('chunk_index', 'N/A')}"
                            )

                            st.markdown(
                                f"*Excerpt:* {citation.get('excerpt', 'N/A')}"
                            )

                            st.divider()

                        else:
                            st.write(citation)

            retrieval_info = result.get("retrieval_info")

            if retrieval_info:
                with st.expander("Retrieval Information"):
                    st.json(retrieval_info)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "citations": citations
            })

        else:

            st.warning("Unable to generate an answer.")