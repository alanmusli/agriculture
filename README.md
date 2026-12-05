# Agriculture RAG System

A retrieval-augmented generation (RAG) assistant for agricultural questions in Macedonian. It answers text and image queries using a pgvector knowledge base built from agricultural publications, with Ollama-served LLM, VLM and embedding models.

## How it works

1. **Query processing.** If an image is uploaded, the vision model describes it first. Weighted Macedonian keywords are then extracted from the question and the image description.
2. **Retrieval.** Four search paths are fused and re-ranked (diagram below).
3. **Answer generation.** The LLM answers in Macedonian using the retrieved documents, plus the current date and live weather and soil data from [Open-Meteo](https://open-meteo.com) for the selected location.

### Retrieval pipeline

```mermaid
flowchart TD
    Q[/Processed query/]

    subgraph P1["Phase 1: Query enrichment"]
        HG([HyDE generator<br/>shennong_agri])
        KE([Keyword extraction<br/>LLM client])
        HA[(Hypothetical answer)]
        KW[(Weighted MK keywords)]
        HG --> HA
        KE --> KW
    end

    subgraph P2["Phase 2: Four-path search"]
        S1([Path 1: Query vector search<br/>bge-m3, weight 1.0])
        S2([Path 2: HyDE vector search<br/>bge-m3, weight 0.5])
        S3([Path 3: Keyword vector search<br/>bge-m3, weight 0.8])
        S4([Path 4: JSONB keyword metadata score<br/>weight 0.6])
    end

    subgraph P3["Phase 3: Fusion"]
        RRF([Deduplication + weighted RRF])
        C[(Top 2K candidates)]
        RRF --> C
    end

    subgraph P4["Phase 3.5: Re-ranking"]
        BM([BM25Okapi re-scoring])
        F[(Final top K documents)]
        BM --> F
    end

    Q --> S1
    Q --> HG
    Q --> KE
    HA --> S2
    KW --> S3
    KW --> S4
    S1 -. candidates .-> S4
    S2 -. candidates .-> S4
    S3 -. candidates .-> S4
    S1 --> RRF
    S2 --> RRF
    S3 --> RRF
    S4 --> RRF
    C --> BM
    Q -. original query .-> BM
```

By default K = 5, and each vector search returns 3K results. Path 4 does not query the database again: it scores the documents found by paths 1-3 against the keywords stored in their metadata.

## Project structure

```
core/                 ingestion, text cleaning/extraction, config
core/retrieval_augmented_generation/   query processing, retrieval, context building, LLM client
db/                   SQLAlchemy models + chat session manager
benchmark/            evaluation scripts, datasets and results
main.py               FastAPI server (POST /api/v1/ask)
docker-compose.yaml   PostgreSQL + pgvector
```

## Setup

Requirements: Python 3.11, Docker, and an [Ollama](https://ollama.com) server.

1. **Configure environment**
   ```bash
   cp .env.example .env    # then set a real POSTGRES_PASSWORD and DATABASE_URL
   ```

2. **Start the database**
   ```bash
   docker compose up -d
   ```

3. **Install dependencies**
   ```bash
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Pull the models** on your Ollama server (names must match `.env`):
   ```bash
   ollama pull minicpm-v
   ollama pull bge-m3
   ```
   The LLM (`shennong_agri`) is a custom Ollama model based on [Sinong1.0-8B](https://modelscope.cn/models/NAULLM/Sinong1.0-8B); `core/download_model.py` downloads the weights.

5. **Load the knowledge base** by restoring the prebuilt dump into a fresh database:
   ```bash
   gunzip -c agriculture_db.sql.gz | docker exec -i database psql -U agronom -d agriculture_db
   ```
   Or ingest your own PDFs: put them in a `data/` folder in the project root, then run
   ```bash
   cd core && python ingestion.py
   ```
   The source PDFs are not included in this repository.

6. **Run the API** from the project root
   ```bash
   PYTHONPATH=core/retrieval_augmented_generation uvicorn main:app --reload
   ```

## Usage

```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -F "query=Кога се сади компир?" \
  -F "location=Скопје"
```
Optional fields: `image` (file upload) and `session_id` (to continue a conversation).
