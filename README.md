# FinAssist AI — Hybrid RAG Financial Customer Support Assistant

## Live Demo

[![Live Demo](https://img.shields.io/badge/Live_Demo-FinAssist_AI-16a34a?style=for-the-badge&logo=vercel)](https://finassist-chat.vercel.app/)

| Resource | Link |
|---|---|
| Live Application | [Launch FinAssist AI](https://finassist-chat.vercel.app/) |
| Backend API | [FastAPI Backend](https://finassist-ai-mach-ac6e.vercel.app/) |
| API Documentation | [Swagger UI](https://finassist-ai-mach-ac6e.vercel.app/docs) |

The application is deployed independently in the cloud using Vercel, Qdrant Cloud, and Gemini API. No local installation is required to access the live demo.

> Note: The application uses free-tier cloud services. Initial requests may experience cold-start latency, and usage is subject to service quotas.

FinAssist AI is an AI-powered financial customer support assistant built using a **Hybrid Retrieval-Augmented Generation (RAG)** architecture. It answers customer questions using a curated financial knowledge base and provides source citations so users can trace answers back to the original documents.

The system combines dense semantic retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and Gemini-powered answer generation.

## Features

- **Hybrid retrieval:** Combines dense vector search and BM25 keyword search.
- **Semantic embeddings:** Uses `BAAI/bge-small-en-v1.5` with 384-dimensional embeddings.
- **Vector database:** Qdrant for persistent vector storage.
- **Reciprocal Rank Fusion:** Combines dense and sparse retrieval rankings.
- **LLM-powered responses:** Uses Google Gemini for grounded answer generation.
- **Source citations:** Displays document names, page numbers, content types, and document codes.
- **Grounding validation:** Checks whether generated citations refer to retrieved sources.
- **Abstention:** Responds when the available knowledge base does not contain sufficient information.
- **Evaluation pipeline:** Includes retrieval, answer quality, citation, numeric fact, and abstention evaluation.
- **Customer interface:** React frontend connected to a FastAPI backend.

## Architecture

```text
                  CUSTOMER
                     |
                     v
             React Frontend
                     |
                     v
              FastAPI Backend
                     |
                     v
              Customer Query
                     |
                     v
             Hybrid Retrieval
                /       \
               /         \
        Dense Search    BM25 Search
         (Qdrant)       (Keyword)
               \         /
                \       /
                     |
                     v
           Reciprocal Rank Fusion
                     |
                     v
              Context Builder
                     |
                     v
              Gemini LLM
                     |
                     v
          Grounding / Citation
               Validation
                     |
                     v
           Answer + Sources
                     |
                     v
              React Frontend
```

### Offline ingestion pipeline

```text
PDF Knowledge Base
        |
        v
Document Extraction
        |
        v
Text Cleaning and Normalization
        |
        v
Section-Aware Chunking
        |
        +-------------------+
        |         |         |
      Policy     FAQ      Tables
        |         |         |
        +-------------------+
                  |
                  v
          Metadata Enrichment
                  |
                  v
           Embedding Preparation
                  |
                  v
       BGE-Small Embedding Model
                  |
                  v
           Qdrant Vector Store
                  |
                  v
          BM25 Dataset Preparation
```

The ingestion and query pipelines are separated so that documents can be processed and indexed independently of customer queries.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database | Qdrant |
| Sparse retrieval | BM25, rank-bm25 |
| Hybrid ranking | Reciprocal Rank Fusion |
| Document processing | PyMuPDF |
| Validation | Pytest |
| Evaluation | Python, Sentence Transformers |

## Knowledge Base

The evaluation knowledge base contains six financial documents covering:

| Document | Domain | Pages |
|---|---|---:|
| sample_1.pdf | Fixed Deposits and Wealth Products | 25 |
| sample_2.pdf | Payments, UPI and Refunds | 25 |
| sample_3.pdf | Credit Cards | 26 |
| sample_4.pdf | Savings Accounts and Banking | 25 |
| sample_5.pdf | Personal Loans | 26 |
| sample_6.pdf | KYC, Compliance and Security | 25 |
| **Total** | **6 documents** | **152** |

### Processed dataset

| Chunk type | Count |
|---|---:|
| Policy chunks | 126 |
| FAQ chunks | 600 |
| Table chunks | 107 |
| **Total prepared chunks** | **833** |

The original extracted dataset contains 832 chunks. One oversized table was split into two embedding-ready chunks, resulting in 833 prepared chunks.

Each chunk contains source metadata such as document name, page range, document code, and content type.

## Retrieval Pipeline

### 1. Dense retrieval

The BGE-Small embedding model converts customer queries and knowledge-base chunks into normalized 384-dimensional vectors.

Qdrant performs cosine-similarity search to retrieve semantically relevant content.

### 2. Sparse retrieval

BM25 retrieves documents based on keyword relevance. This helps with exact financial terminology, product names, policy codes, fees, and numerical values.

### 3. Hybrid ranking

Dense and sparse results are combined using Reciprocal Rank Fusion:

\[
RRF(d)=\sum_{r\in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) is a retrieved document.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) is the document's rank in a retrieval system.
- \(k\) is the RRF constant, configured as 60.

### 4. Context construction

The top retrieved chunks are formatted into a context containing source identifiers such as `[S1]`, `[S2]`, and their corresponding metadata.

### 5. Answer generation

Gemini generates an answer using the retrieved context and a grounding-focused system instruction.

The model is instructed to:
- Answer using the provided evidence only.
- Avoid inventing financial policies or values.
- Cite supporting sources.
- Abstain when sufficient information is unavailable.

### 6. Citation validation

A grounding validator checks whether cited source identifiers exist in the retrieved source list and flags missing or invalid citations.

**Limitation:** Citation validation checks source references, not full factual entailment. Separate evaluation is used to assess answer quality.

## Project Structure

```text
finbase-customer-support-assistant/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── generation/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   │
│   ├── scripts/
│   │   ├── ingest_documents.py
│   │   ├── prepare_embedding_chunks.py
│   │   └── index_documents.py
│   │
│   ├── tests/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   ├── embedding_ready/
│   │   └── qdrant_storage/
│   │
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── evaluation/
│   ├── dataset.json
│   ├── build_dataset.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   ├── evaluate_correctness.py
│   └── results/
│
├── docs/
│   ├── architecture.md
│   └── evaluation.md
│
├── .env.example
├── .gitignore
└── README.md
```

Generated datasets and local Qdrant storage are created during ingestion and indexing. Raw financial PDFs are not included in the repository unless redistribution is permitted.

## Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Google Gemini API key
- Git

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd finbase-customer-support-assistant
```

### 2. Create and activate a Python environment

Windows:

```cmd
python -m venv backend\.venv
backend\.venv\Scripts\activate
```

### 3. Install backend dependencies

```cmd
pip install -r backend\requirements.txt
```

### 4. Configure environment variables

Copy the example configuration:

```cmd
copy .env.example backend\.env
```

Edit `backend/.env`:

```env
APP_NAME=FinAssist AI
APP_ENV=development
DEBUG=true

GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-2.5-flash

QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=finassist_knowledge_base

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSION=384

RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

DENSE_TOP_K=10
SPARSE_TOP_K=10
RERANK_TOP_K=5

CORS_ORIGINS=["http://localhost:5173","http://127.0.0.1:5173"]
```

Keep your API key private. Do not commit `.env` files.

### 5. Add the knowledge-base documents

Place the six permitted financial PDF documents in:

```text
backend/data/raw/
```

### 6. Run document ingestion

From the repository root:

```cmd
python backend\scripts\ingest_documents.py
```

This extracts, cleans, chunks, and enriches the source documents.

### 7. Prepare embedding chunks

```cmd
python backend\scripts\prepare_embedding_chunks.py
```

This prepares the chunks for embedding and splits oversized chunks when necessary.

### 8. Index documents into Qdrant

```cmd
python backend\scripts\index_documents.py
```

This creates the configured Qdrant collection and indexes the prepared document embeddings.

**Warning:** The indexing script recreates the configured collection. Run it only when you intend to rebuild the index.

The first run downloads the embedding model and may take longer.

### 9. Start the backend

From the repository root:

```cmd
python -m uvicorn app.main:app --reload --app-dir backend
```

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

### 10. Start the frontend

Open another terminal:

```cmd
cd frontend
npm install
```

Create `frontend/.env`:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the frontend:

```cmd
npm run dev
```

Frontend:

```text
http://localhost:5173
```

## API Documentation

### POST `/api/chat`

Accepts a customer question and returns a generated answer with source references and retrieval metadata.

**Request:**

```json
{
  "question": "What is the over-limit fee for a credit card?"
}
```

**Example response:**

```json
{
  "answer": "The over-limit fee is 2.5% of the over-limit amount, with a minimum fee of ₹500 [S1].",
  "sources": [
    {
      "citation_id": "S1",
      "source": "sample_3.pdf",
      "page_start": 9,
      "page_end": 9,
      "content_type": "table",
      "document_code": "FB-POL-CC-2026-V5",
      "chunk_id": "..."
    }
  ],
  "grounding": {
    "is_valid": true,
    "cited_source_ids": ["S1"],
    "invalid_source_ids": [],
    "missing_citation": false,
    "is_abstention": false
  },
  "retrieval": {
    "candidate_count": 15,
    "selected_count": 5
  }
}
```

## Evaluation

The evaluation dataset contains 24 questions:

- 18 answerable questions covering the six financial documents.
- 6 unanswerable questions designed to test abstention.

### Retrieval evaluation

Hybrid retrieval was evaluated against expected FAQ chunks.

| Metric | Result |
|---|---:|
| Hit Rate @ 2 | 27.78% |
| Hit Rate @ 5 | 88.89% |
| Hit Rate @ 10 | 100% |
| MRR @ 20 | 0.4472 |

These metrics measure retrieval of the expected FAQ chunks. A policy or table chunk may still provide valid evidence even when the exact expected FAQ chunk is not retrieved.

### Answer evaluation

| Metric | Result |
|---|---:|
| Questions evaluated | 24 |
| Successful evaluations | 24 |
| Expected document coverage | 100% |
| Citation validity | 100% |
| Abstention accuracy | 100% |
| Average latency | 1.639 seconds |

### Correctness evaluation

| Metric | Result |
|---|---:|
| Mean semantic similarity | 0.9256 |
| Numeric fact coverage | 98.08% |
| Expected chunk retrieval | 88.89% |
| Expected chunk citation | 83.33% |
| Expected document coverage | 100% |

Numeric fact coverage was calculated across 13 answerable cases containing extractable numeric facts.

Semantic similarity is an embedding-based comparison, not proof of factual correctness. Citation validity also does not guarantee that a cited source entails every statement.

### Reranking experiment

A cross-encoder reranker was evaluated experimentally but performed worse than the hybrid baseline on this evaluation dataset.

| Metric | Hybrid | Experimental reranking |
|---|---:|---:|
| Hit Rate @ 2 | 27.78% | 11.11% |
| Hit Rate @ 5 | 88.89% | 33.33% |
| MRR @ 20 | 0.4472 | 0.2146 |

The production retrieval pipeline therefore uses hybrid retrieval without the cross-encoder reranker.

### Run evaluation scripts

```cmd
python evaluation\evaluate_retrieval.py
python evaluation\evaluate_answers.py
python evaluation\evaluate_correctness.py
```

Answer evaluation calls the Gemini API and may incur API usage or rate limits.

Results are stored in:

```text
evaluation/results/
```

## Current Limitations

- The knowledge base is limited to the supplied financial documents.
- Citation validation checks source identifiers, not full factual entailment.
- BM25 currently loads its prepared dataset into memory.
- Query rewriting and persistent conversation memory are not implemented in the current pipeline.
- Cross-encoder reranking is experimental and disabled in production retrieval.
- The local development configuration uses persistent local Qdrant storage.
- Public deployment and production security hardening are separate steps.

## Future Improvements

- Add semantic entailment and claim-level verification.
- Improve retrieval ranking with domain-specific evaluation.
- Add query rewriting and conversation memory.
- Add streaming responses.
- Add structured feedback and retrieval observability.
- Add caching and automated regression evaluation.
- Deploy the frontend and backend with managed production infrastructure.

## Testing

Backend tests:

```cmd
pytest backend\tests -v
```

Additional retrieval, ingestion, and evaluation scripts are available under `backend/scripts/` and `evaluation/`.

## Author

Abhijeeth Adepu

Computer Science and Engineering

GitHub: https://github.com/AbhijeethAdepu

---

*FinAssist AI — Evidence-grounded financial customer support using Hybrid RAG.*