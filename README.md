# RAG-10M-Documents

A multi-tenant retrieval-augmented generation (RAG) service that answers questions from a Wikipedia corpus. Queries are isolated by tenant and access-control group, retrieved with hybrid dense and BM25 search in Qdrant, reranked locally, and answered by an OpenAI chat model that cites source documents. Repeated questions are served from Redis.

The stack is built for a large corpus: vectors and the HNSW index live on disk, dense vectors are stored as INT8 with rescoring, and tenant IDs use a Qdrant tenant payload index. The default ingest loads **10,000** English Wikipedia articles (articles shorter than 500 characters are skipped) and chunks them for indexing. Raise `DOC_LIMIT` in `ingest.py` when you want a larger collection.

## Architecture

```text
Client
  │  POST /ask  { question, tenant_id, user_groups }
  ▼
FastAPI (app.py)
  │
  ├─ Redis cache hit ──────────────────────────► cached answer
  │
  └─ cache miss
        │
        ├─ Qdrant hybrid search (dense + BM25)
        │    filter: tenant_id AND acl_groups
        │    k = 40, INT8 rescore, oversampling 2.0
        │
        ├─ FlashRank rerank  →  top 6 chunks
        │
        └─ gpt-4o-mini
             answer from context only, cite [doc_id]
             │
             └─ store JSON in Redis (TTL 1 hour)
```

Ingestion is separate from the API:

```text
Wikimedia Wikipedia (streaming)
  → chunk (1,200 chars, 120 overlap)
  → OpenAI text-embedding-3-small (1,024 dims) + Qdrant/bm25
  → Qdrant collection wiki_10m_arch
  → PostgreSQL record manager (incremental dedup)
  → Redis tenant version bump (invalidates cache)
```

## Features

- **Hybrid retrieval.** Dense cosine vectors (`text-embedding-3-small`, 1,024 dimensions) plus a sparse BM25 vector (`Qdrant/bm25`, IDF modifier), fused by Qdrant hybrid search.
- **Disk-tiered index.** Dense vectors and the HNSW graph are stored on disk. Scalar INT8 quantization (`quantile=0.99`) stays in RAM, and queries rescore with `oversampling=2.0`.
- **Multi-tenant RBAC.** Every chunk carries `tenant_id` and `acl_groups`. Search requires both a matching tenant and at least one overlapping group. `tenant_id` is indexed as a Qdrant tenant field.
- **Reranking.** FlashRank (`ms-marco-MiniLM-L-12-v2`) compresses the top 40 hits down to 6 chunks before the LLM sees them.
- **Grounded answers.** The model is instructed to use only the retrieved context, cite sources inline, and refuse when the context does not contain the answer.
- **Response cache.** Redis keys include the tenant, a tenant cache version, and a hash of the normalized question and groups. TTL is 3,600 seconds. Ingest bumps the version after any add, update, or delete so stale answers drop out.
- **Incremental indexing.** LangChain `SQLRecordManager` on PostgreSQL tracks chunk hashes by `doc_id` and runs `cleanup="incremental"`, so re-runs do not duplicate unchanged documents.
- **Quality and load checks.** Ragas scores faithfulness, answer relevancy, and context precision. Locust splits warm-cache and cold-path traffic.

## Requirements

| Component | Used for | Expected endpoint |
| --- | --- | --- |
| Python 3.12+ | API, ingest, eval, load test | `python3` |
| Qdrant | Vector store (HTTP + gRPC) | `http://localhost:6333` (gRPC `6334`) |
| Redis | Answer cache and tenant versions | `redis://localhost:6379/0` |
| PostgreSQL  | Index record manager | `localhost:5432`, database `rag_meta`, user `rag`, password `ragpassword` |
| OpenAI API | Embeddings and chat | `OPENAI_API_KEY` in `.env` |

Ingest uses `prefer_grpc=True`, so the Qdrant gRPC port must be reachable. The API client uses the HTTP URL.

Local services (Docker examples):

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant

docker run -d --name redis -p 6379:6379 redis:7

docker run -d --name rag-postgres -p 5432:5432 \
  -e POSTGRES_USER=rag \
  -e POSTGRES_PASSWORD=ragpassword \
  -e POSTGRES_DB=rag_meta \
  postgres:16
```

## Setup

From the project directory:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root. `python-dotenv` loads it for ingest, the API, and evaluation.

```bash
OPENAI_API_KEY=sk-...
```

Keep that file out of version control. The key is sent to OpenAI for embeddings, answers, and Ragas judging.

## Ingest

```bash
python ingest.py
```

What it does:

1. Creates the Qdrant collection `wiki_10m_arch` if it does not exist (dense vector `dense`, sparse vector `bm25`, INT8 quantization, on-disk HNSW, payload indexes on `metadata.tenant_id` and `metadata.acl_groups`).
2. Streams `wikimedia/wikipedia`, config `20231101.en`.
3. Keeps articles whose text is at least 500 characters, up to `DOC_LIMIT` (default **10,000**).
4. Assigns tenant and ACL by round-robin:

   | Slot | Tenant | ACL groups |
   | --- | --- | --- |
   | 0 | `acme_corp` | `public` |
   | 1 | `globex_inc` | `engineering` |
   | 2 | `acme_corp` | `finance` |
   | 3 | `globex_inc` | `engineering`, `security` |

5. Splits each article into chunks of 1,200 characters with 120 characters of overlap. Metadata on every chunk: `doc_id` (`wiki_<wikipedia id>`), `title`, `tenant_id`, `acl_groups`.
6. Embeds and upserts through the record manager. Prints added, updated, skipped, and deleted counts plus elapsed time.
7. If anything changed, increments `rag:tenant_ver:<tenant>` in Redis for each tenant.

The first run downloads the Wikipedia stream and calls the embeddings API for every new chunk. Re-running the script is safe: unchanged documents are skipped.

To index more than 10,000 articles, edit `DOC_LIMIT` at the top of `ingest.py` and run ingest again.

## Run the API

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### `POST /ask`

Request body:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `question` | string | required | Natural-language question |
| `tenant_id` | string | `acme_corp` | Must match chunk metadata |
| `user_groups` | string[] | `["public"]` | Caller groups; a chunk matches if any group overlaps |

Example:

```bash
curl -s http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "What is Anarchism and what institutions does it seek to abolish?",
    "tenant_id": "acme_corp",
    "user_groups": ["public"]
  }'
```

Response:

```json
{
  "answer": "Anarchism is a political philosophy ... [wiki_12].",
  "cache_hit": false,
  "latency_ms": {
    "retrieval_and_rerank": 840.12,
    "total": 2410.55
  },
  "sources": [
    {
      "doc_id": "wiki_12",
      "title": "Anarchism",
      "top_rerank_score": 0.91,
      "matched_chunks": 3
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `answer` | Model text. Citations look like `[doc_id]` or `[doc_id \| title]`. If nothing is retrieved, the API returns a fixed refusal and an empty `sources` list without calling the LLM. If context is retrieved but does not contain the answer, the model is prompted to say it does not have enough information. |
| `cache_hit` | `true` when the body was read from Redis. On a hit, `retrieval_and_rerank` is `0.0` and `total` is cache-read time only. |
| `latency_ms.retrieval_and_rerank` | Time through hybrid search and FlashRank. |
| `latency_ms.total` | Time through the LLM call and response assembly. |
| `sources` | Unique documents after rerank, with the best FlashRank score and how many chunks from that document survived. |

A question asked again with the same tenant and the same group set (order does not matter) returns the cached payload until the TTL expires or ingest bumps that tenant's version.

Questions for a tenant or group you did not index against return no chunks. `acme_corp` plus `public` sees one slice of the corpus; `globex_inc` plus `finance` sees a different slice.

## Quality evaluation (Ragas)

Start the API first, then:

```bash
python evaluate_ragas.py
```

The script posts three fixed questions to `http://127.0.0.1:8000/ask`, retrieves the same RBAC-filtered, reranked contexts the API uses, and scores them with `gpt-4o-mini` as the judge:

| Metric | What it measures |
| --- | --- |
| Faithfulness | Whether the answer stays inside the retrieved context |
| Answer relevancy | Whether the answer addresses the question |
| LLM context precision (no reference) | Whether the retrieved chunks are useful for the question |

Two questions are about anarchism and should hit the Wikipedia article. The third asks for Globex Corp quarterly revenue in 2026, which is not in the corpus, so the model should refuse.

Scores print to the terminal and are written to `ragas_benchmark_report.csv` (one row per question).

## Load test (Locust)

With the API running:

```bash
locust -f locustfile.py --headless \
  -u 10 -r 2 -t 60s \
  --host http://127.0.0.1:8000 \
  --csv locust_benchmark
```

| Task | Weight | Behavior |
| --- | --- | --- |
| `/ask [warm-cache]` | 4 | Repeats three fixed questions so Redis can serve them after the first miss |
| `/ask [cold-path]` | 1 | Sends a unique question each time (UUID suffix) so retrieval and the LLM always run |

`-u` is the number of users, `-r` is the spawn rate, and `-t` is the duration. Drop `--headless` to use the Locust web UI at [http://localhost:8089](http://localhost:8089).

`--csv locust_benchmark` writes:

- `locust_benchmark_stats.csv`
- `locust_benchmark_stats_history.csv`
- `locust_benchmark_failures.csv`
- `locust_benchmark_exceptions.csv`

Warm-cache latency should fall to a few milliseconds after the first fill. Cold-path latency includes embedding the query, Qdrant search, reranking, and the chat completion.

## Project layout

```text
RAG-10M-Documents/
├── app.py                          FastAPI /ask endpoint
├── ingest.py                       Wikipedia load, chunk, embed, index
├── evaluate_ragas.py               Ragas quality run against a live API
├── locustfile.py                   Warm-cache and cold-path load test
├── requirements.txt                Pinned Python dependencies
├── .env                            OPENAI_API_KEY (local only)
├── ragas_benchmark_report.csv      Last Ragas run (generated)
└── locust_benchmark_*.csv          Last Locust run (generated)
```

## Configuration

These values are constants in the Python files, not environment variables (except the OpenAI key).

| Setting | Value | File |
| --- | --- | --- |
| Collection | `wiki_10m_arch` | `app.py`, `ingest.py`, `evaluate_ragas.py` |
| Qdrant URL | `http://localhost:6333` | same |
| Redis URL | `redis://localhost:6379/0` | `app.py`, `ingest.py` |
| Postgres URL | `postgresql+psycopg2://rag:ragpassword@localhost:5432/rag_meta` | `ingest.py` |
| Embedding model | `text-embedding-3-small`, 1,024 dimensions | ingest and API |
| Sparse model | `Qdrant/bm25` | ingest and API |
| Chat model | `gpt-4o-mini`, temperature `0` | `app.py` |
| Reranker | `ms-marco-MiniLM-L-12-v2`, top 6 | `app.py`, `evaluate_ragas.py` |
| Candidates before rerank | 40 | `app.py` |
| Chunk size / overlap | 1,200 / 120 | `ingest.py` |
| Document cap | 10,000 | `ingest.py` (`DOC_LIMIT`) |
| Cache TTL | 3,600 seconds | `app.py` |
| Tenants | `acme_corp`, `globex_inc` | `ingest.py` |

Change a host or model in every file that defines it. The API and the evaluator must use the same collection name, vector names (`dense`, `bm25`), and embedding size as ingest.

## Operational notes

- **Empty answers.** If `/ask` always returns the fixed "not enough authorized information" message, the caller `tenant_id` and `user_groups` do not overlap any indexed chunks, or ingest has not finished.
- **Cache after reindex.** A successful ingest that adds, updates, or deletes chunks increments the tenant version. Older Redis entries for that tenant are no longer read. Entries still expire on their own after one hour.
- **OpenAI usage.** Ingest embeds every new chunk. Each cache miss embeds the question once and calls `gpt-4o-mini`. Ragas calls the judge model again for every metric and question.
- **First query after startup.** FastEmbed downloads the BM25 model, and FlashRank downloads its reranker, on first use. Later queries reuse the local files.
- **Scale.** INT8 quantization, on-disk vectors, on-disk HNSW, and the tenant payload index are the pieces that keep a much larger collection practical. Throughput and RAM still depend on Qdrant hardware, `DOC_LIMIT`, and how many cold-path requests miss the cache.
