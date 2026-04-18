# RAG Eval Bench

A system that ingests documents, runs them through **4 RAG pipeline variants**, and compares their performance using [RAGAS](https://github.com/explodinggradients/ragas) evaluation metrics.

## Pipeline Variants

| # | Name | Chunking | Retrieval | Reranking |
|---|------|----------|-----------|-----------|
| 1 | **Baseline** | Fixed-size (512 chars, 64 overlap) | Cosine similarity | — |
| 2 | **Better Chunking** | Semantic (sentence-boundary) | Cosine similarity | — |
| 3 | **Better Retrieval** | Fixed-size | Hybrid (cosine + BM25/RRF) | — |
| 4 | **Full Pipeline** | Semantic | Hybrid | Cross-encoder (ms-marco-MiniLM-L-6-v2) |

## Evaluation Metrics (RAGAS)

- **Faithfulness** — is the answer grounded in the retrieved contexts?
- **Answer Relevancy** — does the answer address the question?
- **Context Precision** — are the retrieved chunks actually relevant?

## Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11, FastAPI |
| RAG | LlamaIndex |
| Vector DB | Qdrant (Docker) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI `gpt-4o-mini` |
| Evaluation | RAGAS |
| CI | GitHub Actions |

## Quick Start

### 1. Prerequisites

- Docker & Docker Compose
- Python 3.11+
- OpenAI API key

### 2. Start Qdrant

```bash
docker-compose up -d
```

### 3. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Set environment variables

```bash
export OPENAI_API_KEY=sk-...
export QDRANT_URL=http://localhost:6333
```

### 5. Run the API

```bash
uvicorn backend.api.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

## API Endpoints

### `POST /ingest`
Upload PDF or plain-text documents. Chunks and indexes them into all 4 pipeline collections in Qdrant.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@my_document.pdf"
```

### `POST /evaluate`
Run a question set through all 4 variants and return RAGAS scores per pipeline.

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "questions": [
      {"question": "What is the main topic?", "ground_truth": "..."},
      {"question": "Who are the key authors?", "ground_truth": "..."}
    ]
  }'
```

**Response:**
```json
{
  "results": [
    {"pipeline": "baseline", "faithfulness": 0.72, "answer_relevancy": 0.81, "context_precision": 0.65},
    {"pipeline": "better_chunking", "faithfulness": 0.78, ...},
    {"pipeline": "better_retrieval", "faithfulness": 0.80, ...},
    {"pipeline": "full_pipeline", "faithfulness": 0.89, ...}
  ],
  "per_sample": { ... }
}
```

### `GET /results`
Return the latest cached evaluation results.

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
rag-eval-bench/
├── backend/
│   ├── ingestion/        # FixedSizeChunker, SemanticChunker
│   ├── retrieval/        # CosineRetriever, HybridRetriever
│   ├── reranking/        # CrossEncoderReranker
│   ├── evaluation/       # RagasEvaluator (faithfulness, answer_relevancy, context_precision)
│   ├── pipelines/        # 4 assembled pipeline variants
│   └── api/              # FastAPI routes
├── frontend/             # React dashboard (phase 2)
├── tests/
├── .github/workflows/    # CI on push
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Architecture

```
Document → Chunker → Qdrant (embeddings)
                           ↓
Query → Retriever → (Reranker) → LLM → Answer
                                         ↓
                              RAGAS Evaluator
                            (faithfulness, relevancy, precision)
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required. Your OpenAI API key. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant instance URL. |

## Roadmap

- [x] Backend — 4 pipeline variants
- [x] FastAPI endpoints (`/ingest`, `/evaluate`, `/results`)
- [x] RAGAS evaluation integration
- [x] GitHub Actions CI
- [ ] React dashboard (phase 2)
- [ ] Async evaluation jobs
- [ ] Persistent results store (PostgreSQL)
- [ ] Additional metrics (context recall, answer correctness)
