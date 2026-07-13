"""
app.py
Streamlit interface for the Intelligent Document Assistant (RAG system).
Allows users to upload a PDF, build a knowledge base from it, and ask
natural language questions grounded in the document's content.
"""

import os
import sys
import tempfile
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from ingestion import load_and_clean_pdf
from chunking import chunk_documents
from embeddings import build_vector_store, load_vector_store
from rag_chain import answer_question


st.set_page_config(page_title="Intelligent Document Assistant", page_icon="📄", layout="wide")

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None


st.title("📄 Intelligent Document Assistant")
st.caption("Upload a PDF and ask questions — answers are generated using Retrieval-Augmented Generation (RAG).")

# --- Sidebar: Upload and settings ---
with st.sidebar:
    st.header("📤 Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    st.header("⚙️ Retrieval Settings")
    chunk_size = st.slider("Chunk size (characters)", min_value=200, max_value=1500, value=500, step=100)
    chunk_overlap = st.slider("Chunk overlap (characters)", min_value=0, max_value=300, value=50, step=10)
    top_k = st.slider("Number of chunks to retrieve (k)", min_value=1, max_value=6, value=3)

    process_button = st.button("Process Document", type="primary", use_container_width=True)

    if st.session_state.processed_filename:
        st.success(f"✅ Ready: {st.session_state.processed_filename}")

# --- Process uploaded document ---
if process_button:
    if uploaded_file is None:
        st.sidebar.error("Please upload a PDF first.")
    else:
        with st.spinner("Extracting text, chunking, and generating embeddings... this may take a moment."):
            # Save uploaded file to a temp location so our existing
            # ingestion functions (which expect a file path) can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            cleaned_text = load_and_clean_pdf(tmp_path)
            documents_dict = {uploaded_file.name: cleaned_text}
            chunks = chunk_documents(documents_dict, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

            vector_store = build_vector_store(chunks, save_path="faiss_index")

            st.session_state.vector_store = vector_store
            st.session_state.processed_filename = uploaded_file.name
            st.session_state.chat_history = []

            os.remove(tmp_path)

        st.sidebar.success(f"Processed {len(chunks)} chunks from {uploaded_file.name}")
        st.rerun()

# --- Try loading a previously saved index if nothing processed yet this session ---
if st.session_state.vector_store is None and os.path.exists("faiss_index"):
    try:
        st.session_state.vector_store = load_vector_store("faiss_index")
        if st.session_state.processed_filename is None:
            st.session_state.processed_filename = "Previously processed document"
    except Exception:
        pass

# --- Main chat interface ---
if st.session_state.vector_store is None:
    st.info("👈 Upload a PDF and click **Process Document** in the sidebar to get started.")
else:
    # Display chat history
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            if entry["sources"]:
                st.caption(f"📎 Source: {', '.join(entry['sources'])}")

    # Chat input
    user_question = st.chat_input("Ask a question about the document...")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating answer..."):
                result = answer_question(user_question, st.session_state.vector_store, k=top_k)
            st.write(result["answer"])
            if result["sources"]:
                st.caption(f"📎 Source: {', '.join(result['sources'])}")

        st.session_state.chat_history.append({
            "question": user_question,
            "answer": result["answer"],
            "sources": result["sources"]
        })