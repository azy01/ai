import re
from typing import Dict, Tuple
from schemas.llm_gateway import SanitizeResponse


class CodeSanitizerService:
    """Detects and redacts secrets, credentials, and PII from source code before LLM ingestion."""

    PATTERNS: Dict[str, Tuple[re.Pattern, str]] = {
        "OPENAI_API_KEY": (
            re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
            "[REDACTED_OPENAI_KEY]",
        ),
        "AWS_ACCESS_KEY": (
            re.compile(r"AKIA[0-9A-Z]{16}"),
            "[REDACTED_AWS_KEY]",
        ),
        "JWT_TOKEN": (
            re.compile(r"ey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
            "[REDACTED_JWT_TOKEN]",
        ),
        "PRIVATE_KEY": (
            re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC )?PRIVATE KEY-----"),
            "[REDACTED_PRIVATE_KEY_BLOCK]",
        ),
        "GENERIC_PASSWORD": (
            re.compile(r"(?i)(password|passwd|secret|api_key|token)\s*=\s*['\"][^'\"]{6,}['\"]"),
            r'\1="[REDACTED_SECRET]"',
        ),
        "EMAIL_ADDRESS": (
            re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
            "[REDACTED_EMAIL]",
        ),
        "IPV4_ADDRESS": (
            re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"),
            "[REDACTED_IPV4]",
        ),
        "CREDIT_CARD": (
            re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
            "[REDACTED_CARD_NUMBER]",
        ),
    }

    def sanitize(self, source_code: str) -> SanitizeResponse:
        sanitized = source_code
        category_counts: Dict[str, int] = {}
        total_redactions = 0

        for category, (pattern, replacement) in self.PATTERNS.items():
            matches = pattern.findall(sanitized)
            if matches:
                count = len(matches)
                category_counts[category] = count
                total_redactions += count
                sanitized = pattern.sub(replacement, sanitized)

        return SanitizeResponse(
            sanitized_code=sanitized,
            redactions_count=total_redactions,
            detected_categories=category_counts,
        )

