# FinReg RAG — Regulatory Document Intelligence

> A production-grade **Retrieval-Augmented Generation** system for fintech regulatory compliance documents.
> Ask questions about Basel III, BaFIN, PSD2, DORA, and KfW — get cited, grounded answers or an honest refusal.

---

## Overview

FinReg RAG is a domain-specific "Ask My Docs" system built across three production phases:

| Phase | Capability |
|-------|-----------|
| **Phase 1 — Fundamentals** | Ingest PDFs + HTML, chunk with section-aware strategies, store in ChromaDB, retrieve with citations |
| **Phase 2 — Production Quality** | Hybrid BM25 + semantic search, cross-encoder re-ranking, LangGraph pipeline, citation enforcement |
| **Phase 3 — Shippable** | RAGAS evaluation dataset (200 Q&A pairs), CI quality gate, prompt versioning |

---

## Document Corpus

| Source | Documents | Format | Authority |
|--------|-----------|--------|-----------|
| Basel Framework (Consolidated) | Full regulatory framework | PDF | BIS/BCBS |
| Basel III — Finalising Reforms | Post-crisis capital reforms (d424) | PDF | BIS/BCBS |
| Basel III — High-Level Summary | Key parameters overview | PDF | BIS/BCBS |
| Basel III Monitoring Report 2025 | Global implementation status | PDF | BIS/BCBS |
| FSI Basel III Implementation Summary | Cross-jurisdictional implementation | PDF | BIS/FSI |
| BaFIN — DORA Documentation Requirements | Digital Operational Resilience Act guidance | PDF | BaFIN |
| BaFIN — Big Data & AI Study | AI governance in financial services | PDF | BaFIN |
| KfW Financial Report 2023 | Annual financial statements | PDF | KfW |
| KfW Financial Report 2024 | Annual financial statements | PDF | KfW |
| PSD2 Directive (EUR-Lex) | Official EU Payment Services Directive text | HTML | EU/EBA |

---

## Architecture

```
                          ┌─────────────────────────────────────────────┐
                          │              LangGraph Pipeline              │
                          │                                              │
  User Question  ──────►  │  expand_query → retrieve → rerank           │
                          │       │              │          │            │
                          │    [HyDE]      [Hybrid RRF]  [Cross-Encoder] │
                          │                     │          │            │
                          │              build_context → generate        │
                          │                              │               │
                          │                      enforce_citation        │
                          │                      /             \         │
                          │              PASS ──►              ◄── FAIL  │
                          │          format_response    decline_response  │
                          └─────────────────────────────────────────────┘
                                   │                        │
                           Cited Answer              "Insufficient
                           [Source 1][Source 2]       Evidence" ✗
```

### Component Stack

```
Embedding Model  │ BAAI/bge-large-en-v1.5 (1024-dim, MTEB top performer for legal text)
Re-ranker        │ cross-encoder/ms-marco-MiniLM-L-6-v2
Vector Store     │ ChromaDB (cosine distance, persistent)
Keyword Search   │ rank-bm25 (BM25Okapi with regulatory stopword list)
Fusion           │ Reciprocal Rank Fusion (k=60, scale-invariant)
LLM              │ Claude claude-sonnet-4-6 (temperature=0, 200K context)
Orchestration    │ LangGraph state machine (7 nodes, conditional citation edge)
API              │ FastAPI + Pydantic v2
Evaluation       │ RAGAS (faithfulness, relevancy, precision, recall, correctness)
CI               │ GitHub Actions — lint + unit tests + RAGAS quality gate
```

---

## Quickstart

### Prerequisites

- Python 3.11+
- Anthropic API key (or OpenAI API key as fallback)

### 1. Install

```bash
git clone <your-repo-url>
cd "RAG Application for Regualtories"
make install
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env`:
```env
ANTHROPIC_API_KEY=sk-ant-...
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-6
```

### 3. Ingest Documents

Downloads all 10 regulatory source documents, parses, chunks, embeds, and stores in ChromaDB + BM25.

```bash
make ingest
```

> Expected time: 30–90 minutes depending on internet speed.
> Downloads ~200 MB of PDFs. Stores ~15,000–25,000 chunks.

**Dry run** (preview what would be downloaded without downloading):
```bash
make ingest-dry-run
```

**Ingest a single authority**:
```bash
make ingest-source SOURCE=bis
make ingest-source SOURCE=bafin
make ingest-source SOURCE=kfw
```

### 4. Query via CLI

```bash
make query Q="What is the minimum CET1 ratio under Basel III?"
make query Q="What are the DORA documentation requirements for ICT incidents?"
make query Q="What obligations does PSD2 place on payment service providers?"
```

### 5. Start API Server

```bash
make serve
```

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## API Reference

### `POST /query`

Ask a regulatory question.

**Request:**
```json
{
  "question": "What is the leverage ratio requirement under Basel III?",
  "regulation_filter": ["Basel III"],
  "top_k": 5,
  "include_source_text": false,
  "prompt_version": null
}
```

**Response (answered):**
```json
{
  "question": "What is the leverage ratio requirement under Basel III?",
  "answer": "Under Basel III, institutions must maintain a minimum Tier 1 leverage ratio of 3% [Source 1]. G-SIBs are subject to a higher leverage ratio buffer of 50% of their risk-weighted capital buffer [Source 2].",
  "declined": false,
  "citations": [
    {
      "source_number": 1,
      "source_name": "Basel III — Finalising Post-Crisis Reforms",
      "authority": "BIS/BCBS",
      "regulation": "Basel III",
      "page_num": 143,
      "section_path": "Chapter 6 > Leverage Ratio",
      "url": "https://www.bis.org/bcbs/publ/d424.pdf",
      "relevance_score": 0.943
    }
  ],
  "metadata": {
    "total_latency_ms": 2100,
    "retrieval_latency_ms": 280,
    "rerank_latency_ms": 190,
    "generation_latency_ms": 1450,
    "chunks_retrieved": 20,
    "chunks_after_rerank": 5,
    "prompt_version": "v1",
    "llm_model": "claude-sonnet-4-6"
  }
}
```

**Response (declined — insufficient evidence):**
```json
{
  "question": "What is the exact surcharge for systemic risk in Appendix Z?",
  "answer": null,
  "declined": true,
  "decline_reason": "The retrieved documents do not contain sufficient evidence...",
  "citations": []
}
```

### `GET /health`

```json
{
  "status": "healthy",
  "chroma_total_chunks": 18432,
  "bm25_indexed": true,
  "version": "1.0.0"
}
```

### `GET /documents`

Returns all ingested source documents with chunk counts.

---

## How It Works

### Chunking Strategy

Three strategies are applied based on document type — configured in `config/settings.yaml`:

| Strategy | Applied To | Logic |
|----------|-----------|-------|
| `semantic_section` | BIS, BaFIN regulatory PDFs | Splits at Article/Chapter boundaries first; never mid-sentence. Preserves regulatory context ("as defined in §3" stays in scope). |
| `html_aware` | PSD2 EUR-Lex HTML | Walks DOM, aligns to `<article>`/`<section>` tags, preserves article numbering. |
| `recursive` | KfW financial reports | LangChain RecursiveCharacterTextSplitter. Better for narrative financial text. |

**Chunk parameters:** 700 tokens target, 100 token overlap. Tokenizer: `tiktoken cl100k_base`.

### Hybrid Retrieval — Reciprocal Rank Fusion

```
RRF score(doc) = Σ  1 / (k + rank_r(doc))    for each retriever r
                 k = 60  (literature-validated constant)
```

- **BM25** excels at precise regulatory terminology (e.g. "SREP", "CET1", "DORA Article 11")
- **Vector search** excels at semantic similarity ("what does the bank need to do" matches "obligations of the institution")
- **RRF** is rank-based and scale-invariant — no alpha hyperparameter tuning needed

### Citation Enforcement

The system **refuses to answer** rather than hallucinate.

```
Stage 1 — Syntactic:
  Answer must contain [Source N] citations.
  If LLM says "INSUFFICIENT_EVIDENCE:" → decline immediately.

Stage 2 — Semantic (LLM-as-judge):
  Decomposes answer into atomic claims.
  Verifies each claim is supported by retrieved passages.
  If any claim is ungrounded → decline with explanation.
```

### Prompt Versioning

Prompts live in `config/prompts/v1/` and are version-controlled separately from code.

```yaml
# config/prompts/active_version.yaml
active_version: "v1"
```

Switch versions without code changes — per-request override also supported via API.

---

## Evaluation (Phase 3)

### Generate Golden Dataset

Auto-generates 200 Q&A pairs from the ingested corpus, stratified by regulation:

```bash
make generate-golden
```

> Costs approximately $15–25 in API calls. Takes ~2 hours.
> Output: `evaluation/golden_dataset/golden_qa_v1.json` (160 eval + 40 held-out)

### Run RAGAS Evaluation

```bash
make evaluate
```

| Metric | CI Threshold | What It Measures |
|--------|-------------|-----------------|
| `faithfulness` | ≥ 0.85 | All claims in the answer supported by retrieved context |
| `answer_relevancy` | ≥ 0.80 | Answer actually addresses the question asked |
| `context_precision` | ≥ 0.70 | Relevant chunks ranked above irrelevant ones |
| `context_recall` | ≥ 0.75 | All relevant passages were retrieved |
| `answer_correctness` | ≥ 0.75 | Answer matches ground truth answer |

> BaFIN/DORA faithfulness threshold is raised to **0.90** — highest bar due to legal compliance consequences.

### CI Quality Gate

Every PR targeting `main` triggers the RAGAS evaluation gate:

```
GitHub Actions → evaluate.yml
  ↓
Download pre-built ChromaDB snapshot (avoids 90-min re-ingestion)
  ↓
Run RAGAS on 50-question CI subset (~5 min)
  ↓
metrics_reporter.py --fail-on-regression
  ↓
Exit 1 (blocks merge) if any metric below threshold
```

---

## Configuration

All runtime parameters live in `config/settings.yaml`. Key settings:

```yaml
llm:
  model: "claude-sonnet-4-6"
  temperature: 0.0            # Deterministic for regulatory accuracy

embeddings:
  model: "BAAI/bge-large-en-v1.5"

retrieval:
  top_k_vector: 20
  top_k_bm25: 20
  top_k_rerank: 5
  hybrid_fusion: "rrf"        # "rrf" | "weighted"
  rrf_k: 60

citation:
  semantic_check_enabled: true
```

To add a new regulatory document — no code changes needed:

```yaml
# config/document_sources.yaml
sources:
  eba:
    - id: "eba_guidelines_2024"
      name: "EBA Guidelines on Internal Governance 2024"
      url: "https://www.eba.europa.eu/.../guidelines.pdf"
      type: "pdf"
      doc_type: "pdf_regulatory"
      regulation: "EBA Guidelines"
      authority: "EBA"
      language: "en"
```

Then re-run `make ingest`.

---

## Project Structure

```
RAG Application for Regualtories/
├── config/
│   ├── settings.yaml              ← All runtime parameters
│   ├── document_sources.yaml      ← Source document registry
│   └── prompts/
│       ├── active_version.yaml    ← Points to v1
│       └── v1/
│           ├── rag_answer.yaml    ← Main answer prompt
│           ├── citation_check.yaml← LLM-as-judge grounding
│           └── query_expansion.yaml← HyDE query expansion
│
├── src/
│   ├── ingestion/                 ← Download → Parse → Chunk
│   ├── embeddings/                ← Encode → ChromaDB → BM25
│   ├── retrieval/                 ← Hybrid RRF → Reranker
│   ├── generation/                ← Prompt → LLM → Citation check
│   ├── pipeline/                  ← LangGraph state machine
│   ├── api/                       ← FastAPI endpoints
│   └── cli/                       ← CLI query + ingest commands
│
├── evaluation/
│   ├── golden_dataset/            ← Q&A generation + storage
│   ├── ragas_evaluator.py         ← RAGAS metric computation
│   ├── metrics_reporter.py        ← CI gate (exits 1 on failure)
│   └── thresholds.yaml            ← Per-metric minimum scores
│
├── tests/
│   ├── unit/                      ← 28 unit tests (all passing)
│   └── integration/
│
├── .github/workflows/
│   ├── ci.yml                     ← Lint + unit tests
│   └── evaluate.yml               ← RAGAS quality gate on PRs
│
└── docker/
    ├── Dockerfile
    └── docker-compose.yml         ← App + ChromaDB server
```

---

## Running Tests

```bash
# All tests
make test

# Unit tests only (fast — no API calls)
make test-unit

# Integration tests (requires API key + ingested data)
make test-integration
```

---

## Docker

```bash
cd docker
docker-compose up --build
```

App runs at `http://localhost:8000`, ChromaDB at `http://localhost:8001`.

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **BGE-large over MiniLM** | Domain-specific vocabulary (CET1, RWA, SREP, STS). MTEB top performer for legal retrieval. |
| **RRF over weighted fusion** | BM25 and cosine scores are on different scales. RRF is rank-based — no alpha tuning required. |
| **LangGraph over plain chains** | Stateful conditional branching for citation pass/fail. Clean observability at each node. |
| **YAML prompt versioning** | A/B test prompts without code deploys. Clean git diffs of prompt evolution. |
| **Semantic-section chunking** | Article-aligned chunks preserve legal meaning. Split mid-article loses referents like "as defined in §3". |
| **Temperature = 0.0** | Deterministic outputs for regulatory accuracy. No variance between runs. |
| **Pre-built ChromaDB in CI** | Re-ingestion takes 30–90 min. Snapshot reduces RAGAS CI step to under 5 minutes. |

---

## Target Use Cases

- **Compliance Officers** — "Under DORA, what documentation must I maintain for ICT third-party providers?"
- **Risk Analysts** — "What is the output floor under finalised Basel III reforms?"
- **Solution Architects at KfW / AirPlus** — "How does PSD2 Article 97 define strong customer authentication?"

---

## Roadmap

- [ ] Streamlit UI for non-technical users
- [ ] Query routing — automatically detect regulation type and filter retrieval
- [ ] Langfuse / Langsmith tracing integration (Project 3)
- [ ] Multi-language support (German BaFIN documents)
- [ ] EBA Interactive Single Rulebook ingestion
- [ ] Cohere Rerank API as cloud alternative to local cross-encoder

---

## License

MIT
