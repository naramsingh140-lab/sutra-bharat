"""C-Sutra — Unified Sutra + C + Turbo Indian AI-First Programming Language (v11.0.0)."""

from .lexer import Lexer, LexerError
from .parser import Parser, ParserError
from .interpreter import Interpreter, RuntimeErrorSutra
from .ai_engine import Tensor
from .c_sutra_compiler import compile_to_native_binary, CSutraTranspiler
from .sutra_linter import check_sutra_source
from .sutra_turbo import SutraToPythonTranspiler, run_turbo

__version__ = "11.0.0"
__all__ = [
    "Lexer", "LexerError", "Parser", "ParserError",
    "Interpreter", "RuntimeErrorSutra", "Tensor",
    "compile_to_native_binary", "CSutraTranspiler", "check_sutra_source",
    "SutraToPythonTranspiler", "run_turbo", "__version__",
]
