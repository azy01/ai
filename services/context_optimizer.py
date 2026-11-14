from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken library not installed. Falling back to heuristic token counting.")


class ContextOptimizerService:
    """Manages prompt context budgeting, token counting via tiktoken, and intelligent truncation/pruning."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self._encoder = None
        if TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.error(f"Failed to load tiktoken encoding '{encoding_name}': {e}")

    def count_tokens(self, text: str) -> int:
        """Count exact tokens for a text string using tiktoken."""
        if not text:
            return 0
        if self._encoder:
            return len(self._encoder.encode(text))
        # Heuristic fallback: ~4 chars per token in English
        return max(1, len(text) // 4)

    def optimize_context(
        self,
        chunks: List[Dict[str, Any]],
        max_token_budget: int,
        content_key: str = "content"
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Prunes or selects context chunks to fit within a strict token budget.
        Returns the selected chunks and the total token count.
        """
        selected_chunks: List[Dict[str, Any]] = []
        accumulated_tokens = 0

        for chunk in chunks:
            text = chunk.get(content_key, "")
            token_count = self.count_tokens(text)

            if accumulated_tokens + token_count <= max_token_budget:
                chunk["token_count"] = token_count
                selected_chunks.append(chunk)
                accumulated_tokens += token_count
            else:
                # If there's partial space remaining and we want to fit as much as possible
                remaining_tokens = max_token_budget - accumulated_tokens
                if remaining_tokens > 50:  # Only truncate if meaningful context fits
                    truncated_text = self.truncate_to_tokens(text, remaining_tokens)
                    chunk_copy = dict(chunk)
                    chunk_copy[content_key] = truncated_text
                    chunk_copy["token_count"] = remaining_tokens
                    chunk_copy["truncated"] = True
                    selected_chunks.append(chunk_copy)
                    accumulated_tokens += remaining_tokens
                break

        return selected_chunks, accumulated_tokens

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate a string to stay strictly within a maximum token count."""
        if self._encoder:
            tokens = self._encoder.encode(text)
            if len(tokens) <= max_tokens:
                return text
            return self._encoder.decode(tokens[:max_tokens]) + "\n...[truncated due to token limit]"
        
        # Fallback character approximation
        char_limit = max_tokens * 4
        if len(text) <= char_limit:
            return text
        return text[:char_limit] + "\n...[truncated due to token limit]"

