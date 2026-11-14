# Enterprise AI Middleware Platform

An asynchronous, unified Enterprise AI Middleware Platform built with **FastAPI**, **LangChain**, and **Python**. The platform provides three specialized modules:

1. **LLM Gateway**: Analyzes Python codebase Abstract Syntax Trees (AST), detects security vulnerabilities, sanitizes PII and credentials, and streams code reviews back using LangChain over Server-Sent Events (SSE).
2. **CRM RAG Pipeline**: Ingests multi-touchpoint CRM interaction records into a local vector store, leverages `tiktoken` to enforce strict context budget optimization, and executes a LangChain Map-Reduce chain to synthesize executive account briefs.
3. **Retail Data Pipeline**: Uses Pandas to clean messy transaction datasets (handling missing values via median/interpolation/zero-fill), applies salted SHA-256 masking to customer IDs and payment tokens, and outputs forecasting-ready time-series datasets.

---

## Directory Structure

```
├── app.py                     # Central FastAPI application & lifecycle mounts
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables configuration template
├── README.md                  # System architecture & usage documentation
├── core/
│   ├── __init__.py
│   └── config.py              # Pydantic v2 application settings
├── routers/
│   ├── __init__.py
│   ├── llm_gateway.py         # /api/v1/llm-gateway (AST inspection, sanitization, streaming review)
│   ├── crm_rag.py             # /api/v1/crm-rag (Ingest, query, Map-Reduce summary)
│   └── retail_pipeline.py     # /api/v1/retail (Clean, mask, forecasting export)
├── services/
│   ├── __init__.py
│   ├── ast_analyzer.py        # Python AST parser & dangerous node inspector
│   ├── sanitizer.py           # Regex & entropy PII/Secret redaction
│   ├── context_optimizer.py   # tiktoken context window & token budget optimizer
│   ├── crm_rag_service.py     # Local vector store & Map-Reduce summarizer
│   └── retail_cleaner.py      # Pandas data cleaning, ID masking & aggregation
├── schemas/
│   ├── __init__.py
│   ├── llm_gateway.py         # Request/response validation models for code analysis
│   ├── crm_rag.py             # Request/response models for CRM records & RAG
│   └── retail.py              # Request/response models for retail datasets
└── tests/
    ├── __init__.py
    ├── test_llm_gateway.py    # Unit tests for AST parser & sanitizer
    ├── test_crm_rag.py        # Unit tests for tiktoken budget & Map-Reduce
    └── test_retail_pipeline.py# Unit tests for Pandas cleaning & masking
```

---

## Quickstart

### 1. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
```
*(Optional: Provide `OPENAI_API_KEY` in `.env` for production LangChain inference. A fallback offline deterministic mode is included for testing without external API keys).*

### 3. Launch Platform
```bash
uvicorn app:app --reload --port 8000
```
Interactive OpenAPI documentation will be accessible at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Module Capabilities

### 1. LLM Gateway (`/api/v1/llm-gateway`)
- `POST /api/v1/llm-gateway/ast-inspect`: Analyzes Python AST for functions, classes, imports, and dangerous calls (`eval`, `exec`, `os.system`, `subprocess`).
- `POST /api/v1/llm-gateway/sanitize`: Scans source code and redacts API keys (OpenAI, AWS, JWTs) and PII (emails, IPs, card numbers).
- `POST /api/v1/llm-gateway/stream-review`: Combines AST analysis, sanitization, and streams a code review back using LangChain via `text/event-stream` (SSE).

### 2. CRM RAG Pipeline (`/api/v1/crm-rag`)
- `POST /api/v1/crm-rag/ingest`: Batch ingests CRM touchpoints, notes, deal values, and stages into the vector store.
- `POST /api/v1/crm-rag/query`: Retrieves relevant context chunks, capped strictly to a `tiktoken` token budget limit.
- `POST /api/v1/crm-rag/map-reduce-summary`: Executes a two-stage LangChain Map-Reduce pipeline (Map: interaction highlights; Reduce: executive sales brief).

### 3. Retail Data Pipeline (`/api/v1/retail`)
- `POST /api/v1/retail/clean-and-mask`: Ingests raw batch retail transactions, handles nulls (`fill_median`, `interpolate`, `fill_zero`, `drop`), and applies salted SHA-256 hashing to sensitive IDs.
- `POST /api/v1/retail/forecasting-export`: Resamples transactions into daily SKU and Store aggregates with net revenue for predictive time-series forecasting.

---

## Running Automated Tests
```bash
pytest tests/ -v
```

