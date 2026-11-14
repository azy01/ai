import pytest
from services.ast_analyzer import ASTAnalyzerService
from services.sanitizer import CodeSanitizerService


def test_ast_analyzer_parses_functions_and_classes():
    code = """
import os
import math

class DataProcessor:
    def __init__(self, name: str):
        self.name = name

    async def compute(self, x: int) -> int:
        \"\"\"Async compute docstring.\"\"\"
        return x * 2

def execute_unsafe(cmd: str):
    eval(cmd)
    os.system(cmd)
"""
    analyzer = ASTAnalyzerService()
    res = analyzer.analyze(code)

    assert res.valid_syntax is True
    assert "os" in res.imports
    assert "math" in res.imports

    class_names = [c.name for c in res.classes]
    assert "DataProcessor" in class_names

    func_names = [f.name for f in res.functions]
    assert "compute" in func_names
    assert "execute_unsafe" in func_names

    # Check security flags
    rules = [flag.rule for flag in res.security_flags]
    assert "DANGEROUS_CALL_EVAL" in rules
    assert "DANGEROUS_CALL_OS_SYSTEM" in rules


def test_ast_analyzer_handles_syntax_error():
    bad_code = "def broken_func(:\n    pass"
    analyzer = ASTAnalyzerService()
    res = analyzer.analyze(bad_code)
    assert res.valid_syntax is False
    assert "SyntaxError" in res.error


def test_sanitizer_redacts_secrets_and_pii():
    sensitive_code = """
api_key = "sk-abcdef1234567890abcdef1234567890abcdef"
aws_id = "AKIA1234567890ABCDEF"
contact_email = "engineer@enterprise.internal"
server_ip = "192.168.1.105"
"""
    sanitizer = CodeSanitizerService()
    res = sanitizer.sanitize(sensitive_code)

    assert "[REDACTED_OPENAI_KEY]" in res.sanitized_code
    assert "[REDACTED_AWS_KEY]" in res.sanitized_code
    assert "[REDACTED_EMAIL]" in res.sanitized_code
    assert "[REDACTED_IPV4]" in res.sanitized_code
    assert res.redactions_count >= 4
    assert res.detected_categories.get("OPENAI_API_KEY") == 1

