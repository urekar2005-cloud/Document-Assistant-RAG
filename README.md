# 📄 Intelligent Document Assistant using Retrieval-Augmented Generation (RAG)

An AI-powered document assistant that lets users upload PDF documents (reports, policies, manuals, filings) and ask natural language questions about them. The system retrieves the most relevant sections of the document using semantic search and generates grounded, context-aware answers using a Large Language Model — instead of relying on the LLM's general knowledge, every answer is backed by actual content from the uploaded document.

Built as an end-to-end portfolio project covering the full RAG pipeline: ingestion, chunking, embedding, vector storage, retrieval, and generation.

---

## 🎯 Problem Statement

Organizations store large volumes of information in PDFs — reports, policies, manuals, and internal documentation. Employees often spend significant time manually searching through these documents to find relevant information. This project builds a system that allows users to upload a document and ask questions directly, receiving accurate, source-grounded answers in seconds.

---

## 🏗️ Architecture

![Architecture Diagram](docs/architecture_diagram.png)

The pipeline follows six phases:

1. **Document Ingestion** — Extract raw text from uploaded PDFs and clean it (remove excess whitespace, page-number artifacts, broken line breaks).
2. **Document Chunking** — Split cleaned text into overlapping, semantically coherent chunks using a recursive character-based splitter.
3. **Embedding Generation** — Convert each chunk into a dense vector representation using an open-source sentence embedding model.
4. **Vector Storage** — Store all chunk embeddings in a FAISS vector index for fast similarity search.
5. **Retrieval** — Given a user's question, embed the question and retrieve the top-k most semantically similar chunks from the FAISS index.
6. **Answer Generation** — Pass the retrieved chunks as context to an LLM (Groq's Llama 3.3 70B), which generates a grounded answer, explicitly declining to answer if the information isn't present in the retrieved context.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM (answer generation) | Groq API — Llama 3.3 70B Versatile |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (open-source, runs locally) |
| Vector database | FAISS (CPU) |
| Orchestration | LangChain |
| PDF parsing | pypdf |
| Web interface | Streamlit |
| Language | Python 3.13 |

---

## 📁 Project Structure

```
Document_Assistant_RAG_Project/
├── data/
│   ├── raw_pdfs/              # Source PDF documents
│   └── processed/             # (reserved for cached processed text)
├── docs/
│   └── architecture_diagram.png
├── src/
│   ├── __init__.py
│   ├── ingestion.py            # PDF text extraction and cleaning
│   ├── chunking.py             # Text splitting and chunk-size comparison
│   ├── embeddings.py           # Embedding generation and FAISS storage
│   └── rag_chain.py            # Retrieval + LLM answer generation
├── faiss_index/                # Saved FAISS vector index (generated at runtime)
├── app.py                      # Streamlit application
├── test_setup.py               # Environment verification script
├── requirements.txt
├── .env                        # API keys (not committed to GitHub)
├── .gitignore
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/urekar2005-cloud/Document-Assistant-RAG.git
cd Document-Assistant-RAG
```

### 2. Create a virtual environment
```powershell
py -m venv venv
.\venv\Scripts\Activate
```

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Get a free Groq API key
1. Go to [console.groq.com/keys](https://console.groq.com/keys)
2. Sign in and click **Create API Key**
3. Copy the key

### 5. Create a `.env` file in the project root
```
GROQ_API_KEY=your_actual_groq_api_key_here
```

### 6. Run the application
```powershell
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 🚀 Usage

1. Upload a PDF document using the sidebar uploader.
2. Adjust chunk size, chunk overlap, and top-k retrieval settings if desired (defaults work well for most documents).
3. Click **Process Document** — this extracts, cleans, chunks, and embeds the document, then builds a FAISS index.
4. Ask questions about the document in the chat box.
5. Each answer includes the source document it was generated from, and the system will explicitly say so if a question can't be answered from the document's content.

---

## 📊 Chunk Size Comparison

As part of this project, multiple chunk sizes were tested and compared to evaluate the tradeoff between granularity and context preservation. Results from testing on a 365-page real-world SEBI regulatory filing (Draft Red Herring Prospectus):

| Chunk Size (chars) | Overlap | Number of Chunks | Avg. Chunk Length |
|---|---|---|---|
| 200 | 20 | 10,071 | 151 |
| 500 | 50 | 3,995 | 373 |
| 1000 | 100 | 1,818 | 816 |

**Observations:**
- Smaller chunks (200 chars) produce more granular, precise matches but risk losing surrounding context needed to fully answer a question.
- Larger chunks (1000 chars) retain more context per chunk but reduce retrieval precision, since a single chunk may cover multiple unrelated topics.
- A chunk size of **500 characters with 50-character overlap** was chosen as the default for this project, balancing retrieval precision with contextual completeness.

---

## 🧪 Sample Evaluation

The system was tested on two documents: a synthetic sample company report and a real SEBI Draft Red Herring Prospectus (DRHP) filing.

| Question | Result |
|---|---|
| "What was the total revenue for fiscal year 2025?" | ✅ Correctly answered with the exact figure and source chunk |
| "What are the main risk factors mentioned in the report?" | ✅ Correctly summarized from multiple relevant chunks |
| "How many employees does the company have?" | ✅ Correctly answered |
| "What is the company's plan for AI safety regulation?" (off-topic, intentionally unrelated) | ✅ Correctly declined: *"I don't have enough information in the document to answer that."* |
| "What percentage of revenue comes from Telangana?" (real DRHP) | ✅ Correctly retrieved and cited exact percentage figures |

This confirms the system is **grounded** — it answers accurately from retrieved content and does not hallucinate when information isn't present in the document.

---

## 📌 Notes on Design Decisions

- **Open-source embeddings**: `all-MiniLM-L6-v2` was chosen over a paid embedding API to keep the project fully free to run, while still providing strong semantic search quality for document Q&A use cases.
- **Groq for LLM inference**: Chosen for its free tier and very fast response times, which matter for an interactive chat-based application.
- **FAISS over other vector databases**: Lightweight, runs entirely locally with no external service dependency, and is well-suited for single-document or small-corpus use cases like this one.

---

## 🔮 Future Improvements

- Support for multi-document knowledge bases with document-level filtering
- Re-ranking retrieved chunks using a cross-encoder for improved precision
- Table-aware chunking for documents with heavy tabular content (e.g., financial statements)
- Persistent chat history across sessions
- Deployment to Streamlit Community Cloud for public access

---


