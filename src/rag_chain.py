"""
rag_chain.py
Combines the FAISS retriever with the Groq LLM to build a full
Retrieval-Augmented Generation (RAG) pipeline: retrieve relevant
chunks, then generate a grounded answer using those chunks as context.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from embeddings import load_vector_store

load_dotenv()


# Prompt template that instructs the LLM to answer ONLY using the
# retrieved context, and to say so clearly if the answer isn't present.
# This is important for grounded, hallucination-resistant answers.
RAG_PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the provided context from a document.

Rules:
- Only use information from the context below to answer.
- If the answer is not contained in the context, say "I don't have enough information in the document to answer that."
- Be concise and direct.
- If relevant, mention which part of the document the information came from.

Context:
{context}

Question: {question}

Answer:"""


def get_llm():
    """
    Returns a configured ChatGroq LLM instance.
    """
    api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=api_key, temperature=0.2)
    return llm


def format_retrieved_chunks(chunks) -> str:
    """
    Formats retrieved Document objects into a single context string,
    labeling each chunk with its source for traceability.

    Args:
        chunks: List of LangChain Document objects from similarity_search.

    Returns:
        A formatted context string.
    """
    formatted = []
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        formatted.append(f"[Chunk {i+1} - Source: {source}]\n{chunk.page_content}")
    return "\n\n".join(formatted)


def answer_question(question: str, vector_store, k: int = 3) -> dict:
    """
    Full RAG pipeline: retrieve relevant chunks for the question,
    then generate a grounded answer using the LLM.

    Args:
        question: The user's natural language question.
        vector_store: A loaded FAISS vector store.
        k: Number of chunks to retrieve.

    Returns:
        A dictionary with keys "answer" and "sources".
    """
    # Step 1: Retrieve relevant chunks
    retrieved_chunks = vector_store.similarity_search(question, k=k)

    if not retrieved_chunks:
        return {
            "answer": "I don't have enough information in the document to answer that.",
            "sources": []
        }

    # Step 2: Format context and build prompt
    context = format_retrieved_chunks(retrieved_chunks)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    formatted_prompt = prompt.format(context=context, question=question)

    # Step 3: Generate answer with Groq
    llm = get_llm()
    response = llm.invoke(formatted_prompt)

    # Step 4: Collect unique sources for citation
    sources = list(set(chunk.metadata.get("source", "unknown") for chunk in retrieved_chunks))

    return {
        "answer": response.content,
        "sources": sources
    }


if __name__ == "__main__":
    vector_store = load_vector_store("faiss_index")

    test_questions = [
        "What was the total revenue for fiscal year 2025?",
        "What are the main risk factors mentioned in the report?",
        "How many employees does the company have?",
        "What is the company's plan for AI safety regulation?"  # intentionally off-topic
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        result = answer_question(question, vector_store, k=3)
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")