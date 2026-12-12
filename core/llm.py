import logging
from functools import lru_cache
from core.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_ollama_llm(temperature: float = 0.2):
    """Returns a cached ChatOllama instance configured from application settings."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        try:
            from langchain_community.chat_models import ChatOllama
        except Exception as e:
            logger.warning(f"Could not import ChatOllama: {e}")
            return None

    return ChatOllama(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=temperature,
    )
