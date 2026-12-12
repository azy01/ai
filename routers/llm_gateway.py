import json
import asyncio
import logging
from typing import AsyncGenerator
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse

from core.config import settings
from core.llm import get_ollama_llm
from schemas.llm_gateway import (
    ASTAnalysisResponse,
    SanitizeRequest,
    SanitizeResponse,
    CodeReviewRequest,
)
from services.ast_analyzer import ASTAnalyzerService
from services.sanitizer import CodeSanitizerService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/llm-gateway", tags=["LLM Gateway & Code Review"])


def get_ast_analyzer() -> ASTAnalyzerService:
    return ASTAnalyzerService()


def get_sanitizer() -> CodeSanitizerService:
    return CodeSanitizerService()


@router.post("/ast-inspect", response_model=ASTAnalysisResponse)
async def inspect_code_ast(
    payload: SanitizeRequest,
    analyzer: ASTAnalyzerService = Depends(get_ast_analyzer),
):
    """Parses Python source code into an AST and inspects structure, imports, and security risks."""
    return analyzer.analyze(payload.source_code)


@router.post("/sanitize", response_model=SanitizeResponse)
async def sanitize_code(
    payload: SanitizeRequest,
    sanitizer: CodeSanitizerService = Depends(get_sanitizer),
):
    """Scans and masks credentials, API keys, tokens, and PII from Python code."""
    return sanitizer.sanitize(payload.source_code)


async def generate_code_review_stream(
    code_req: CodeReviewRequest,
    ast_meta: ASTAnalysisResponse,
    sanitized_code: str,
) -> AsyncGenerator[str, None]:
    """Generates streaming review feedback via local Ollama or deterministic engine."""
    yield f"data: {json.dumps({'event': 'started', 'status': f'AST parsed, sanitized. Connecting to Ollama ({settings.OLLAMA_MODEL})...'})}\n\n"
    await asyncio.sleep(0.05)

    # Stream AST highlights
    summary_header = {
        "event": "ast_summary",
        "functions_detected": [f.name for f in ast_meta.functions],
        "classes_detected": [c.name for c in ast_meta.classes],
        "imports": ast_meta.imports,
        "security_flags_count": len(ast_meta.security_flags),
    }
    yield f"data: {json.dumps(summary_header)}\n\n"
    await asyncio.sleep(0.05)

    # Stream via local Ollama
    ollama_llm = get_ollama_llm()
    if ollama_llm:
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are a concise Principal Security Auditor. "
                    "Skip lengthy deliberation and respond immediately with short, direct bullet points "
                    "covering only critical Security, Performance, and Architecture issues.",
                ),
                (
                    "user",
                    "Filename: {filename}\n"
                    "Focus Areas: {focus}\n"
                    "Security Flags from AST: {sec_flags}\n\n"
                    "Sanitized Code:\n```python\n{code}\n```\n\n"
                    "Provide a thorough code review:",
                ),
            ])
            chain = prompt | ollama_llm | StrOutputParser()

            sec_flags_desc = [f"{f.severity}: {f.description} (line {f.lineno})" for f in ast_meta.security_flags]
            async for chunk in chain.astream({
                "filename": code_req.filename,
                "focus": ", ".join(code_req.focus_areas),
                "sec_flags": sec_flags_desc or "None",
                "code": sanitized_code,
            }):
                if not chunk:
                    continue
                yield f"data: {json.dumps({'event': 'token', 'chunk': chunk})}\n\n"

            yield f"data: {json.dumps({'event': 'completed'})}\n\n"
            return
        except Exception as e:
            logger.warning(f"Ollama stream fallback: {e}")
            yield f"data: {json.dumps({'event': 'warning', 'message': f'Ollama stream fallback: {str(e)}'})}\n\n"

    # Deterministic streaming review fallback
    feedback_sections = [
        "### 🛡️ Automated Code & Security Review\n",
        f"**Target File**: `{code_req.filename}`\n",
        f"**Syntax Status**: {'Valid ✅' if ast_meta.valid_syntax else 'Syntax Error ❌'}\n\n",
        "#### 1. Security & AST Policy Analysis\n",
    ]

    if ast_meta.security_flags:
        for flag in ast_meta.security_flags:
            feedback_sections.append(
                f"- **[{flag.severity}]** Line {flag.lineno}: `{flag.rule}` - {flag.description}\n"
            )
    else:
        feedback_sections.append("- No dangerous AST patterns (eval, exec, subprocess) detected.\n")

    feedback_sections.extend([
        "\n#### 2. Architecture & Metrics\n",
        f"- **Lines of Code**: {ast_meta.lines_of_code}\n",
        f"- **Functions Defined**: {len(ast_meta.functions)} ({', '.join(f.name for f in ast_meta.functions) or 'None'})\n",
        f"- **Classes Defined**: {len(ast_meta.classes)} ({', '.join(c.name for c in ast_meta.classes) or 'None'})\n",
        f"- **External Imports**: {', '.join(ast_meta.imports) or 'None'}\n\n",
        "#### 3. Sanitation Verification\n",
        "- All detected credentials, API keys, and PII markers were successfully redacted prior to review.\n",
    ])

    for chunk in feedback_sections:
        yield f"data: {json.dumps({'event': 'token', 'chunk': chunk})}\n\n"
        await asyncio.sleep(0.04)

    yield f"data: {json.dumps({'event': 'completed'})}\n\n"


@router.post("/stream-review")
async def stream_code_review(
    payload: CodeReviewRequest,
    analyzer: ASTAnalyzerService = Depends(get_ast_analyzer),
    sanitizer: CodeSanitizerService = Depends(get_sanitizer),
):
    """
    Parses code AST, sanitizes credentials/PII, and streams a code review back using LangChain.
    Returns a Server-Sent Events (SSE) text/event-stream.
    """
    # 1. Parse AST
    ast_res = analyzer.analyze(payload.source_code)
    if not ast_res.valid_syntax:
        raise HTTPException(status_code=400, detail=f"Invalid Python Code: {ast_res.error}")

    # 2. Sanitize Code
    sanitized_res = sanitizer.sanitize(payload.source_code)

    # 3. Stream Review Response
    return StreamingResponse(
        generate_code_review_stream(payload, ast_res, sanitized_res.sanitized_code),
        media_type="text/event-stream",
    )

