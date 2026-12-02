import hashlib
import os
from typing import Any

import streamlit as st
from sentence_transformers import SentenceTransformer

from rag_assistant import (
    DocumentChunk,
    build_faiss_index,
    create_chunks,
    extract_pdf_pages,
    generate_answer,
    retrieve_chunks,
)


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def get_api_key() -> str:
    configured_key = os.getenv("GEMINI_API_KEY", "")
    return st.sidebar.text_input(
        "Gemini API key",
        value=configured_key,
        type="password",
        help="Used only for Gemini requests. Set GEMINI_API_KEY to avoid entering it here.",
    ).strip()


def initialize_session() -> None:
    defaults: dict[str, Any] = {
        "document_hash": None,
        "document_name": None,
        "chunks": [],
        "index": None,
        "messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def index_upload(uploaded_file: Any) -> None:
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    if file_hash == st.session_state.document_hash:
        return

    st.session_state.document_hash = None
    st.session_state.document_name = None
    st.session_state.chunks = []
    st.session_state.index = None
    st.session_state.messages = []
    try:
        with st.spinner("Reading and indexing your PDF..."):
            pages = extract_pdf_pages(file_bytes)
            chunks = create_chunks(pages, uploaded_file.name)
            embedder = load_embedding_model()
            index = build_faiss_index(chunks, embedder)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        return

    st.session_state.document_hash = file_hash
    st.session_state.document_name = uploaded_file.name
    st.session_state.chunks = chunks
    st.session_state.index = index
    st.session_state.messages = []
    st.success(f"Indexed {len(pages)} pages into {len(chunks)} searchable chunks.")


def show_sources(sources: list[DocumentChunk]) -> None:
    with st.expander("Sources"):
        for number, chunk in enumerate(sources, start=1):
            st.markdown(f"**[{number}] {chunk.source}, page {chunk.page_number}**")
            st.caption(chunk.text)


def main() -> None:
    st.set_page_config(page_title="Document Assistant", page_icon="📄", layout="centered")
    initialize_session()

    st.title("📄 Document Assistant")
    st.caption("Ask questions about your PDF and get answers grounded in its contents.")

    with st.sidebar:
        st.header("Your document")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        api_key = get_api_key()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if uploaded_file is None:
        st.info("Upload a text-based PDF to get started. Scanned PDFs need OCR before they can be searched.")
        return

    index_upload(uploaded_file)
    if st.session_state.index is None:
        return

    st.caption(f"Currently searching: **{st.session_state.document_name}**")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                show_sources(message["sources"])

    prompt = st.chat_input("Ask a question about this document")
    if not prompt:
        return
    if not api_key:
        st.warning("Add a Gemini API key in the sidebar to ask questions.")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        embedder = load_embedding_model()
        sources = retrieve_chunks(prompt, st.session_state.index, st.session_state.chunks, embedder)
        history = st.session_state.messages[:-1]
        with st.chat_message("assistant"):
            with st.spinner("Searching the document and generating an answer..."):
                answer = generate_answer(
                    prompt,
                    sources,
                    api_key,
                    history=history,
                    model=GEMINI_MODEL,
                )
            st.markdown(answer)
            if sources:
                show_sources(sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not answer this question: {error}")


if __name__ == "__main__":
    main()
