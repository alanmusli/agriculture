# Agriculture RAG System

A retrieval-augmented generation (RAG) assistant for agricultural questions in Macedonian. It answers text and image queries using a pgvector knowledge base built from agricultural publications, with Ollama-served LLM, VLM and embedding models.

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

5. **Load the knowledge base**, either restore the prebuilt dump:
   ```bash
   gunzip -c agriculture_db.sql.gz | docker exec -i database psql -U "$POSTGRES_USER" -d agriculture_db
   ```
   or ingest the PDFs in `data/` yourself:
   ```bash
   cd core && python ingestion.py
   ```

6. **Run the API**
   ```bash
   uvicorn main:app --reload
   ```

## Usage

```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -F "query=Кога се сади компир?" \
  -F "location=Скопје"
```
Optional fields: `image` (file upload) and `session_id` (to continue a conversation).
