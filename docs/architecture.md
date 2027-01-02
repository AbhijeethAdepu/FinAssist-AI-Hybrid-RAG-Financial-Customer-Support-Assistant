# FinAssist AI — System Architecture

## 1. Overview

FinAssist AI is a financial customer support assistant built using a Hybrid Retrieval-Augmented Generation (RAG) architecture.

The system retrieves relevant information from a financial knowledge base and passes the retrieved evidence to a Large Language Model (LLM) to generate grounded responses with source citations.

The architecture separates document ingestion from online question answering.

### Design objectives

- Provide accurate, evidence-grounded financial answers.
- Support semantic and exact keyword-based retrieval.
- Preserve source metadata for traceability.
- Avoid hallucinated financial information.
- Abstain when the knowledge base lacks sufficient evidence.
- Evaluate retrieval and answer quality independently.

## 2. High-Level Architecture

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
                Chat API
                     |
                     v
              Customer Query
                     |
                     v
              Hybrid Retrieval
                 /       \
                /         \
        Dense Retrieval   BM25
            Qdrant       Sparse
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
          Citation / Grounding Check
                     |
                     v
             Answer + Sources
                     |
                     v
                Frontend
```

![FinAssist AI System Architecture](assets/finassist-architecture.svg)

## 3. Technology Stack

| Layer | Technology |
|---|---|
| User interface | React, Vite |
| API layer | FastAPI |
| Language model | Google Gemini |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database | Qdrant |
| Sparse retrieval | BM25 |
| Hybrid ranking | Reciprocal Rank Fusion |
| Document extraction | PyMuPDF |
| Data processing | Python |
| Evaluation | Python, Sentence Transformers |

## 4. Offline Document Ingestion

The ingestion pipeline prepares financial documents for retrieval.

### 4.1 Document extraction

The current knowledge base contains six financial PDF documents covering:

- Fixed deposits and wealth products
- Payments, UPI and refunds
- Credit cards
- Savings accounts and banking
- Personal loans
- KYC, compliance and security

PyMuPDF extracts page-level text and tables.

### 4.2 Cleaning and normalization

The extracted content is cleaned before chunking.

Processing includes:

- Whitespace normalization.
- Currency symbol normalization.
- Table cell normalization.
- Preservation of source document and page metadata.
- Logging of extraction warnings.

Raw extracted values are preserved where correction cannot be established from the source.

### 4.3 Chunking strategy

Three chunk types are generated.

| Chunk type | Strategy |
|---|---|
| Policy | Section-aware chunking |
| FAQ | One question-and-answer record per chunk |
| Table | Header-aware row grouping |

This approach preserves financial information in a form suitable for retrieval.

FAQ records are kept separate because different questions can contain similar language but different financial values or conditions.

Table chunks preserve column headers so that retrieved values retain their meaning.

### 4.4 Metadata enrichment

Each chunk includes relevant metadata:

- Chunk ID
- Source document
- Page start and end
- Content type
- Document code
- Category
- Effective date
- Table-specific metadata where applicable

Deterministic UUID5 identifiers are used for reproducible chunk IDs.

### 4.5 Embedding preparation

The embedding preparation step checks chunk lengths and splits oversized table chunks.

The BGE-Small embedding model generates normalized 384-dimensional vectors.

The prepared dataset is saved as JSONL for indexing and sparse retrieval.

## 5. Online Retrieval Pipeline

### 5.1 Dense retrieval

Dense retrieval converts the customer query into an embedding using BGE-Small.

Qdrant performs cosine-similarity search against the stored document vectors.

Dense retrieval helps identify relevant content even when the customer's wording differs from the wording in the policy documents.

### 5.2 Sparse retrieval

BM25 performs keyword-based retrieval using the prepared JSONL dataset.

The tokenizer converts text into lowercase word tokens.

BM25 is useful for:

- Exact financial terminology.
- Product names.
- Policy identifiers.
- Fee percentages.
- Transaction codes.
- Specific financial values.

The BM25 index is loaded once and cached in memory.

### 5.3 Hybrid retrieval

Dense and sparse retrieval results are combined using Reciprocal Rank Fusion (RRF).

The implementation uses:

\[
RRF(d)=\sum_{r\in R}\frac{1}{60+rank_r(d)}
\]

Where:

- \(d\) represents a document chunk.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) is the rank of the chunk in a retrieval system.
- 60 is the RRF constant.

Chunks retrieved by both methods receive contributions from both rankings.

The combined results are sorted by their RRF scores.

### 5.4 Candidate selection

The RAG service retrieves a larger candidate set before selecting the final context.

The current pipeline retrieves up to 20 hybrid candidates and selects up to five chunks for context construction.

A diversity pass preserves the original ranking rather than removing similar-looking FAQ records. This is important because similar financial questions can contain different values, eligibility rules, and conditions.

### 5.5 Cross-encoder experiment

A cross-encoder reranker was evaluated as an experimental retrieval stage.

It performed worse than the hybrid baseline on the current evaluation dataset, so it is not enabled in the production retrieval path.

Its scores are relevance logits, not calibrated probabilities.

## 6. Context Construction

The context builder formats selected chunks into a structured prompt.

Each source receives an identifier:

```text
[S1]
[S2]
[S3]
```

Source information includes:

- Document filename.
- Page range.
- Content type.
- Document code.
- Retrieved content.

The source identifiers are used by Gemini when generating citations.

## 7. Answer Generation

Gemini generates responses using the retrieved context and a system instruction focused on evidence-grounded answers.

The prompt instructs the model to:

1. Use only the provided financial evidence.
2. Avoid inventing fees, rates, limits, or eligibility conditions.
3. Cite supporting sources.
4. State when information is unavailable.
5. Clearly identify partially supported answers.
6. Use simple, professional customer-support language.

The generation temperature is configured to 0.1.

## 8. Grounding and Citation Validation

After generation, the grounding validator checks citation references.

It verifies:

- Whether cited source IDs exist.
- Whether any cited IDs are invalid.
- Whether the answer is missing a citation.
- Whether the response is an abstention.

The validator checks citation integrity, not complete factual entailment. A valid source identifier does not guarantee that every generated claim is supported by that source.

Separate correctness evaluation is therefore used.

## 9. API Layer

FastAPI exposes the customer question-answering endpoint.

### Available endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Service status |
| GET | `/health` | Health check |
| POST | `/api/chat` | Submit a customer question |
| GET | `/docs` | Interactive API documentation |

### Chat request

```json
{
  "question": "What is the over-limit fee for a credit card?"
}
```

### Chat response

The response includes:

- Generated answer.
- Source references.
- Grounding validation.
- Retrieval statistics.

The API returns HTTP 400 for invalid questions and a generic HTTP 500 response for unexpected internal errors.

## 10. Frontend

The React frontend communicates with the FastAPI backend.

The customer can:

- Submit a financial question.
- Read the generated response.
- Inspect source references.
- View document and page information.
- Continue asking questions.

The frontend uses `VITE_API_BASE_URL` to configure the backend URL.

CORS origins are configurable through backend settings.

## 11. Storage and Runtime Design

The current local setup uses:

- Qdrant persistent local storage for dense vectors.
- A prepared JSONL dataset for BM25.
- In-memory caching for the embedding model and BM25 index.

The local Qdrant database is stored under:

```text
backend/data/qdrant_storage/
```

The prepared BM25 dataset is stored under:

```text
backend/data/embedding_ready/chunks.jsonl
```

Generated datasets and local vector storage are excluded from Git. They must be recreated or supplied when setting up another environment.

## 12. Architectural Limitations and Future Work

Current limitations:

- BM25 is loaded into memory rather than stored in a dedicated sparse search service.
- Conversation history is not yet used for query rewriting.
- Persistent conversation memory is not implemented.
- Citation validation does not perform claim-level entailment.
- Cross-encoder reranking is disabled because of evaluation results.
- Production authentication, rate limiting, and advanced observability remain future improvements.

Potential enhancements:

- Claim-level evidence verification.
- Query rewriting using conversation context.
- Streaming responses.
- User feedback and answer-quality monitoring.
- Retrieval caching.
- Automated evaluation in CI.
- Managed Qdrant deployment.
- Production authentication and rate limiting.

---

**FinAssist AI — Evidence-grounded financial customer support using Hybrid RAG.**