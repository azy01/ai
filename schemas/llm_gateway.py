from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ASTFunctionInfo(BaseModel):
    name: str
    lineno: int
    args: List[str]
    is_async: bool = False
    docstring: Optional[str] = None
    decorators: List[str] = Field(default_factory=list)


class ASTClassInfo(BaseModel):
    name: str
    lineno: int
    methods: List[str] = Field(default_factory=list)
    base_classes: List[str] = Field(default_factory=list)
    docstring: Optional[str] = None


class SecurityFlag(BaseModel):
    lineno: int
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    rule: str
    description: str


class ASTAnalysisResponse(BaseModel):
    valid_syntax: bool
    error: Optional[str] = None
    functions: List[ASTFunctionInfo] = Field(default_factory=list)
    classes: List[ASTClassInfo] = Field(default_factory=list)
    imports: List[str] = Field(default_factory=list)
    security_flags: List[SecurityFlag] = Field(default_factory=list)
    lines_of_code: int = 0


class SanitizeRequest(BaseModel):
    source_code: str = Field(..., description="Raw Python code to sanitize for PII and secrets")
    preserve_structure: bool = Field(True, description="Attempt to maintain valid syntax during masking")


class SanitizeResponse(BaseModel):
    sanitized_code: str
    redactions_count: int
    detected_categories: Dict[str, int]


class CodeReviewRequest(BaseModel):
    source_code: str = Field(..., description="Python source code to review")
    filename: Optional[str] = "module.py"
    focus_areas: List[str] = Field(default_factory=lambda: ["Security", "Performance", "Clean Architecture"])
    stream: bool = True

