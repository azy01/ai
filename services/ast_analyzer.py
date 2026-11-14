import ast
from typing import List, Tuple
from schemas.llm_gateway import ASTAnalysisResponse, ASTFunctionInfo, ASTClassInfo, SecurityFlag


class ASTAnalyzerService:
    """Parses Python source code AST to extract metadata, inspect structure, and flag dangerous operations."""

    DANGEROUS_CALLS = {
        "eval": ("CRITICAL", "Arbitrary code execution via eval()"),
        "exec": ("CRITICAL", "Arbitrary code execution via exec()"),
        "os.system": ("HIGH", "Subshell execution via os.system()"),
        "os.popen": ("HIGH", "Subshell execution via os.popen()"),
        "subprocess.Popen": ("HIGH", "Process invocation via subprocess.Popen()"),
        "subprocess.call": ("HIGH", "Process invocation via subprocess.call()"),
        "subprocess.run": ("HIGH", "Process invocation via subprocess.run()"),
        "pickle.loads": ("HIGH", "Insecure deserialization via pickle.loads()"),
        "pickle.load": ("HIGH", "Insecure deserialization via pickle.load()"),
    }

    def analyze(self, source_code: str) -> ASTAnalysisResponse:
        try:
            tree = ast.parse(source_code)
        except SyntaxError as e:
            return ASTAnalysisResponse(
                valid_syntax=False,
                error=f"SyntaxError at line {e.lineno}, offset {e.offset}: {e.msg}",
                lines_of_code=len(source_code.splitlines()),
            )

        functions: List[ASTFunctionInfo] = []
        classes: List[ASTClassInfo] = []
        imports: List[str] = []
        security_flags: List[SecurityFlag] = []

        for node in ast.walk(tree):
            # Check Imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imports.append(f"{module}.{alias.name}")

            # Check Function Definitions
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [arg.arg for arg in node.args.args]
                docstring = ast.get_docstring(node)
                decorators = [self._get_decorator_name(d) for d in node.decorator_list]
                functions.append(
                    ASTFunctionInfo(
                        name=node.name,
                        lineno=node.lineno,
                        args=args,
                        is_async=isinstance(node, ast.AsyncFunctionDef),
                        docstring=docstring,
                        decorators=decorators,
                    )
                )

            # Check Class Definitions
            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                base_classes = [self._get_name(b) for b in node.bases]
                classes.append(
                    ASTClassInfo(
                        name=node.name,
                        lineno=node.lineno,
                        methods=methods,
                        base_classes=base_classes,
                        docstring=ast.get_docstring(node),
                    )
                )

            # Check Dangerous Calls / Security Patterns
            elif isinstance(node, ast.Call):
                call_name = self._get_call_name(node.func)
                if call_name in self.DANGEROUS_CALLS:
                    severity, desc = self.DANGEROUS_CALLS[call_name]
                    security_flags.append(
                        SecurityFlag(
                            lineno=node.lineno,
                            severity=severity,
                            rule=f"DANGEROUS_CALL_{call_name.upper().replace('.', '_')}",
                            description=desc,
                        )
                    )

        return ASTAnalysisResponse(
            valid_syntax=True,
            functions=functions,
            classes=classes,
            imports=sorted(list(set(imports))),
            security_flags=security_flags,
            lines_of_code=len(source_code.splitlines()),
        )

    def _get_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        return "<complex>"

    def _get_call_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            value_name = self._get_name(node.value)
            return f"{value_name}.{node.attr}"
        return ""

    def _get_decorator_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        elif isinstance(node, ast.Call):
            return self._get_call_name(node.func)
        return "<decorator>"

