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

# shennong_agri is Qwen3-based and writes a <think> block before answering unless told not to.
# On the home PC (model partly on CPU, ~4 tokens/s) that block alone can take 10-30 minutes per call,
# and it eats the num_predict budget of short calls (keywords, HyDE). Off by default; LLM_THINKING=true turns it on.
LLM_THINKING = os.getenv("LLM_THINKING", "false").lower() == "true"
# Seconds before a model request is abandoned (and retried by the benchmarks). Without it, a request the
# server dropped leaves the client waiting forever.
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "900"))


def llm_options() -> dict:
    """Extra OllamaLLM arguments for the text LLM (shennong_agri): thinking mode and request timeout."""
    return {"reasoning": LLM_THINKING, "client_kwargs": {"timeout": LLM_TIMEOUT}}


def client_timeout() -> dict:
    """OllamaLLM arguments for other models (VLM, judge): request timeout only."""
    return {"client_kwargs": {"timeout": LLM_TIMEOUT}}