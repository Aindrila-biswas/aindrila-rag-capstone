
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Ollama configuration
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)
EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"
)
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# Vector database collection
COLLECTION_NAME = "campus_policies"


def get_llm():
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_ctx=NUM_CTX,
        temperature=0
    )


def get_embeddings():
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )


# Langfuse configuration

from langfuse import get_client
from langfuse.langchain import CallbackHandler


def get_langfuse():
    return get_client()


def get_langfuse_handler():
    return CallbackHandler()