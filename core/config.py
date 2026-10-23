import os
from dotenv import load_dotenv
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "agriculture_knowledge")
LLM_MODEL = os.getenv("LLM_MODEL", "shennong_agri")
VLM_MODEL = os.getenv("VLM_MODEL", "minicpm-v")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
os.environ.setdefault("OLLAMA_HOST", OLLAMA_BASE_URL)