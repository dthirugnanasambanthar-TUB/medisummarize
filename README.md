# MediSummarize

> An AI-powered clinical note summarisation and search system that ingests unstructured patient notes, extracts structured SOAP summaries using LLaMA 3.3 70B, and enables semantic search across all notes — with async job processing, JWT auth, LLM cost observability, and automated eval gates.

---

## Why It Matters

Clinicians spend up to 2.5 hours per day on documentation. MediSummarize reduces note review time by transforming messy, unstructured clinical prose into structured SOAP format in under 5 seconds — with every inference logged, costed, and evaluated against a quality gate.

Built with GDPR-aware design (EU Supabase region, PII-conscious architecture) for the German healthcare market.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Client                           │
│  POST /summarise  │  POST /search  │  GET /health   │
└────────────────┬────────────────────────────────────┘
                 │ JWT (Bearer Token)
┌────────────────▼────────────────────────────────────┐
│              FastAPI Gateway (Python)                │
│  Rate Limit · Input Validation (Pydantic) · Auth    │
└──────┬──────────────────────┬───────────────────────┘
       │                      │
┌──────▼──────┐      ┌────────▼──────────┐
│  Celery +   │      │  RAG Pipeline     │
│  Redis Queue│      │  pgvector embed   │
│  (async     │      │  + semantic search│
│   workers)  │      │  + Groq LLaMA     │
└──────┬──────┘      └────────┬──────────┘
       │                      │
┌──────▼──────────────────────▼──────────┐
│  Supabase Postgres + pgvector          │
│  notes · chunks · summaries · llm_logs │
└──────────────────────┬─────────────────┘
                       │
┌──────────────────────▼─────────────────┐
│  Supabase Storage (raw uploads)        │
│  Redis (job queue + task results)      │
└────────────────────────────────────────┘
```

**Components:**
- **FastAPI** — REST API with JWT-protected endpoints and Pydantic validation
- **Celery + Redis** — async job queue for non-blocking note processing
- **RAG Pipeline** — sentence-transformers embeddings + pgvector similarity search
- **Groq (LLaMA 3.3 70B)** — structured SOAP extraction with JSON-mode output
- **Supabase** — Postgres + pgvector + Storage, EU region (eu-west-1)
- **LLM Logger** — every inference logged with tokens, cost (EUR), and latency

---

## Tech Stack

- **Language:** Python 3.9
- **API Framework:** FastAPI + Uvicorn
- **LLM:** Groq API — LLaMA 3.3 70B Versatile
- **Embeddings:** sentence-transformers `all-MiniLM-L6-v2` (local, no API cost)
- **Vector DB:** Supabase pgvector
- **Database:** Supabase Postgres (eu-west-1)
- **Async Queue:** Celery + Redis
- **Auth:** JWT (python-jose + passlib/bcrypt)
- **Text Splitting:** LangChain RecursiveCharacterTextSplitter
- **Evals:** ROUGE + cosine semantic similarity (scikit-learn)
- **Validation:** Pydantic v2

---

## Features

- **RAG pipeline** with metadata-enriched chunks for high-precision retrieval (9/10 allergy detection accuracy)
- **SOAP summarisation** using LLaMA 3.3 70B with structured JSON output and Pydantic validation
- **Cache-aside pattern** — summaries cached in Postgres, p95 latency drops from ~5s to <100ms on cache hit
- **Async job processing** — Celery worker with Redis broker, automatic retry with exponential backoff
- **JWT authentication** — bcrypt password hashing, user enumeration prevention
- **LLM observability** — every inference logged with model, prompt tokens, completion tokens, cost in EUR, latency
- **Eval runner** — ROUGE-1 + semantic similarity gate, blocks CI if pass rate drops below 70%
- **Synthetic data pipeline** — 50 labelled patient notes generated with controlled variety across 10 clinical templates

---

## Getting Started

### Prerequisites

- Python 3.9+
- A [Supabase](https://supabase.com) account (free tier)
- A [Groq](https://console.groq.com) API key (free tier)
- A [Redis Cloud](https://redis.io/try-free) instance (free tier)
- Git

### Installation

```bash
# Clone the repo
git clone https://github.com/dthirugnanasambanthar-TUB/medisummarize.git
cd medisummarize

# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows
# source venv/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

```env
# Groq
GROQ_API_KEY=gsk_your_key_here

# Supabase
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_anon_key_here

# Redis
REDIS_URL=redis://default:password@host:port

# JWT
JWT_SECRET_KEY=your_32_char_random_secret
JWT_ALGORITHM=HS256
JWT_EXPIRY_MINUTES=60

# LLM Cost (EUR per 1k tokens)
COST_PER_1K_PROMPT_TOKENS=0.00006
COST_PER_1K_COMPLETION_TOKENS=0.00006
```

### Database Setup

Run these SQL scripts in your Supabase SQL Editor in order:

```sql
-- 1. Enable pgvector
create extension if not exists vector;

-- 2. Chunks table
create table document_chunks (
    id uuid primary key default gen_random_uuid(),
    note_id text not null,
    chunk_index integer not null,
    chunk_text text not null,
    embedding vector(384),
    created_at timestamp with time zone default now()
);
create index on document_chunks
using ivfflat (embedding vector_cosine_ops) with (lists = 100);

-- 3. Summaries cache
create table summaries (
    id uuid primary key default gen_random_uuid(),
    note_id text unique not null,
    subjective text not null,
    objective text not null,
    assessment text not null,
    plan text not null,
    created_at timestamp with time zone default now()
);

-- 4. LLM logs
create table llm_logs (
    id uuid primary key default gen_random_uuid(),
    note_id text,
    model text not null,
    prompt_tokens integer not null,
    completion_tokens integer not null,
    total_tokens integer not null,
    cost_eur numeric(10, 6) not null,
    latency_ms integer not null,
    success boolean not null,
    error text,
    created_at timestamp with time zone default now()
);

-- 5. Users
create table users (
    id uuid primary key default gen_random_uuid(),
    email text unique not null,
    hashed_password text not null,
    created_at timestamp with time zone default now()
);

-- 6. Search function
create or replace function search_chunks(
    query_embedding vector(384),
    match_count int default 5
)
returns table (note_id text, chunk_text text, similarity float)
language sql stable as $$
    select note_id, chunk_text,
           1 - (embedding <=> query_embedding) as similarity
    from document_chunks
    order by similarity desc
    limit match_count;
$$;
```

### Generate Seed Data

```bash
# Generate 50 synthetic patient notes
python fixtures/generate_notes.py

# Ingest notes into pgvector
cd rag && python pipeline.py
```

### Running the API

You need three terminals:

**Terminal 1 — FastAPI:**
```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — Celery worker:**
```bash
celery -A workers.celery_app worker --loglevel=info --pool=solo
```

**Terminal 3 — API docs:**
Open [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/health` | No | Health check |
| POST | `/api/v1/auth/register` | No | Register a new user |
| POST | `/api/v1/auth/login` | No | Login, returns JWT token |
| POST | `/api/v1/summarise` | Yes | Synchronous SOAP summarisation |
| POST | `/api/v1/summarise/async` | Yes | Queue async summarisation job |
| GET | `/api/v1/tasks/{task_id}` | Yes | Check async job status |
| POST | `/api/v1/search` | Yes | Semantic search across all notes |

### Example: Summarise a Note

```bash
# 1. Login
curl -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "demo@medisummarize.dev", "password": "Demo1234!"}'

# 2. Use the token
curl -X POST http://localhost:8000/api/v1/summarise \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"note_id": "note_001"}'
```

### Example: Search Across Notes

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "does any patient have a penicillin allergy?", "top_k": 5}'
```

---

## Running Evals

```bash
cd evals
python eval_runner.py
```

**Eval methodology:**
- 10-note sample from 50 synthetic labelled notes
- **Subjective + Objective:** ROUGE-1 F1 ≥ 0.30 + semantic similarity ≥ 0.65
- **Assessment:** semantic similarity ≥ 0.65 only (ROUGE unreliable for short clinical diagnoses)
- **Plan:** excluded — ground truth contains information not present in raw_text (known data quality limitation)
- **CI gate:** fails if pass rate < 70%

**Current results:** 7/10 (70%) — meets threshold

---

## Project Structure

```
medisummarize/
├── api/
│   ├── routers/
│   │   ├── notes.py       # /summarise, /search, /tasks
│   │   └── auth.py        # /register, /login
│   ├── auth.py            # JWT utilities
│   ├── main.py            # FastAPI app entry point
│   └── schemas.py         # Pydantic request/response models
├── rag/
│   ├── chunker.py         # RecursiveCharacterTextSplitter
│   ├── embedder.py        # sentence-transformers local embeddings
│   ├── retriever.py       # pgvector similarity search
│   ├── store.py           # Supabase read/write operations
│   ├── summariser.py      # Groq SOAP extraction with cache
│   ├── llm_logger.py      # Token + cost + latency logging
│   └── pipeline.py        # End-to-end ingest pipeline
├── workers/
│   ├── celery_app.py      # Celery + Redis configuration
│   └── tasks.py           # summarise_note_task with retry
├── evals/
│   └── eval_runner.py     # ROUGE + semantic eval with CI gate
├── fixtures/
│   ├── generate_notes.py  # Synthetic data generator
│   └── patient_notes.json # 50 labelled synthetic notes
├── .env.example
├── requirements.txt
└── README.md
```

---

## What I Learned

*[Your section — write this yourself]*

---

## Limitations & Known Issues

- Negation handling: semantic search cannot reliably distinguish "penicillin allergy" from "no known penicillin allergy" — a known limitation of embedding-based retrieval in clinical NLP
- Ground truth for `plan` field in synthetic data was generated independently of `raw_text`, making it unreliable for eval
- Celery worker requires `--pool=solo` on Windows due to multiprocessing limitations

---

## Author

Built by [dthirugnanasambanthar-TUB](https://github.com/dthirugnanasambanthar-TUB) as a portfolio project demonstrating production AI engineering patterns.
