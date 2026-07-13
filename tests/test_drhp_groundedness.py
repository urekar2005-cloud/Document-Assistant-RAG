"""
test_drhp_groundedness.py
Runs the groundedness test questions against the DRHP vector store
and prints results for the evaluation report.
"""

import os
import sys

# Add src/ to the import path
sys.path.append(os.path.join(os.getcwd(), "src"))

from embeddings import load_vector_store
from rag_chain import answer_question

vector_store = load_vector_store("faiss_index")

test_questions = [
    "What was the total revenue for the latest fiscal year?",
    "What are the main risk factors mentioned in this document?",
    "How many stores does the company operate?",
    "What is the company's plan for AI safety regulation?",  # intentionally off-topic
]

for q in test_questions:
    print(f"\n{'='*70}")
    print(f"Q: {q}")
    result = answer_question(q, vector_store, k=3)
    print(f"A: {result['answer']}")
    print(f"Sources: {result['sources']}")