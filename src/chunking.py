"""
chunking.py
Splits cleaned document text into semantically meaningful chunks
for embedding and retrieval. Supports comparing multiple chunk sizes.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Splits a single text string into overlapping chunks.

    Args:
        text: The cleaned document text.
        chunk_size: Target number of characters per chunk.
        chunk_overlap: Number of overlapping characters between
            consecutive chunks, which helps preserve context across
            chunk boundaries.

    Returns:
        A list of text chunks (strings).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return chunks


def chunk_documents(documents: dict, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Chunks multiple documents and attaches metadata to each chunk so we
    know which source file and chunk index it came from.

    Args:
        documents: Dictionary mapping filename -> cleaned text
            (this is the output of load_all_pdfs_from_folder).
        chunk_size: Target number of characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        A list of dictionaries, each with keys:
            "text": the chunk content
            "source": the filename it came from
            "chunk_id": index of this chunk within its source document
    """
    all_chunks = []

    for filename, text in documents.items():
        chunks = chunk_text(text, chunk_size, chunk_overlap)
        for idx, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": filename,
                "chunk_id": idx
            })

    return all_chunks


def compare_chunk_sizes(text: str, sizes_to_test: list = None) -> None:
    """
    Prints a comparison of how many chunks result from different
    chunk_size settings, to help decide which size works best for
    a given type of document. This directly supports the project
    guideline to compare multiple chunk sizes.

    Args:
        text: Sample text to test chunking on.
        sizes_to_test: List of chunk_size values to compare.
            Defaults to [200, 500, 1000] if not provided.
    """
    if sizes_to_test is None:
        sizes_to_test = [200, 500, 1000]

    print("\n--- Chunk Size Comparison ---")
    for size in sizes_to_test:
        overlap = max(20, int(size * 0.1))  # 10% overlap, minimum 20 chars
        chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)
        avg_len = sum(len(c) for c in chunks) / len(chunks) if chunks else 0
        print(f"chunk_size={size:>5} | overlap={overlap:>4} | "
              f"num_chunks={len(chunks):>3} | avg_chunk_length={avg_len:.0f}")


if __name__ == "__main__":
    import os
    from ingestion import load_all_pdfs_from_folder

    test_folder = os.path.join("data", "raw_pdfs")
    docs = load_all_pdfs_from_folder(test_folder)

    # Combine all text for the comparison demo
    combined_text = " ".join(docs.values())

    # Run the chunk size comparison (satisfies project guideline)
    compare_chunk_sizes(combined_text)

    # Now actually chunk using our chosen default size (500/50)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)

    print(f"\nTotal chunks created (chunk_size=500): {len(chunks)}")
    print("\n--- First 2 chunks ---")
    for c in chunks[:2]:
        print(f"\nSource: {c['source']} | Chunk ID: {c['chunk_id']}")
        print(f"Text: {c['text'][:200]}...")