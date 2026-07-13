"""
embeddings.py
Generates vector embeddings for text chunks using an open-source
HuggingFace model, and builds/saves a FAISS vector store for
similarity search.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# Using a small, fast, open-source embedding model.
# 384-dimensional embeddings, good quality-to-speed tradeoff for a
# beginner project running on CPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """
    Loads and returns the HuggingFace embedding model.
    This will download the model (~80MB) the first time it's run.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return embeddings


def build_vector_store(chunks: list, save_path: str = "faiss_index") -> FAISS:
    """
    Builds a FAISS vector store from a list of chunk dictionaries
    (as produced by chunk_documents in chunking.py) and saves it
    to disk.

    Args:
        chunks: List of dicts with keys "text", "source", "chunk_id".
        save_path: Folder path where the FAISS index will be saved.

    Returns:
        The FAISS vector store object.
    """
    embeddings = get_embedding_model()

    # Convert our chunk dicts into LangChain Document objects,
    # keeping source/chunk_id as metadata for citing sources later.
    documents = [
        Document(
            page_content=chunk["text"],
            metadata={"source": chunk["source"], "chunk_id": chunk["chunk_id"]}
        )
        for chunk in chunks
    ]

    print(f"Generating embeddings for {len(documents)} chunks... "
          f"(this may take a moment on first run)")

    vector_store = FAISS.from_documents(documents, embeddings)

    vector_store.save_local(save_path)
    print(f"Vector store saved to: {save_path}")

    return vector_store


def load_vector_store(save_path: str = "faiss_index") -> FAISS:
    """
    Loads a previously saved FAISS vector store from disk.

    Args:
        save_path: Folder path where the FAISS index was saved.

    Returns:
        The loaded FAISS vector store object.
    """
    embeddings = get_embedding_model()
    vector_store = FAISS.load_local(
        save_path,
        embeddings,
        allow_dangerous_deserialization=True  # Safe here: we created this file ourselves
    )
    return vector_store


if __name__ == "__main__":
    import os
    from ingestion import load_all_pdfs_from_folder
    from chunking import chunk_documents

    test_folder = os.path.join("data", "raw_pdfs")
    docs = load_all_pdfs_from_folder(test_folder)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)

    vector_store = build_vector_store(chunks, save_path="faiss_index")

    # Quick similarity search test
    query = "What was the total revenue?"
    print(f"\n--- Test query: '{query}' ---")
    results = vector_store.similarity_search(query, k=2)

    for i, result in enumerate(results):
        print(f"\nResult {i+1} (source: {result.metadata['source']}, "
              f"chunk_id: {result.metadata['chunk_id']}):")
        print(result.page_content[:300])