"""Indentation-aware Lexer for Sutra (Clean, Respectful Indian AI-First Language)."""

from dataclasses import dataclass
from typing import List, Optional


class LexerError(Exception):
    def __init__(self, message: str, line: int, col: int):
        super().__init__(f"Sutra Error [<stdin>:{line}:{col}]: Lexer Error: {message}")
        self.line = line
        self.col = col


@dataclass
class Token:
    type: str
    value: object
    line: int
    col: int

    def __repr__(self) -> str:
        return f"Token({self.type}, {self.value!r}, {self.line}:{self.col})"


KEYWORDS = {
    "mano": "MANO",
    "dikhao": "DIKHAO",
    "agar": "AGAR",
    "warna": "WARNA",
    "to": "TO",
    "jabtak": "JABTAK",
    "har": "HAR",
    "mein": "MEIN",
    "kaam": "KAAM",
    "intezar": "INTEZAR",
    "asinc": "ASINC",
    "ek_do": "EK_DO",
    "chhota_kaam": "CHHOTA_KAAM",
    "kaksha": "KAKSHA",
    "wapas": "WAPAS",
    "laao": "LAAO",
    "jaise": "JAISE",
    "as": "JAISE",
    "roko": "ROKO",
    "aage": "AAGE",
    "sahi": "BOOL",
    "galat": "BOOL",
    "khali": "KHALI",
    "aur": "AND",
    "ya": "OR",
    "nahi": "NAHI",
    "koshish": "KOSHISH",
    "pakdo": "PAKDO",
    "aakhir": "AAKHIR",
    "uthao": "UTHAO",
    "saath": "SAATH",
    "chhodo": "CHHODO",
    "maango": "MAANGO",
    "mitao": "MITAO",
    "global_naam": "GLOBAL_NAAM",
}


class Lexer:
    def __init__(self, source: str):
        self.source = source.replace("\r\n", "\n").replace("\r", "\n")
        self.pos = 0
        self.line = 1
        self.col = 1
        self.tokens: List[Token] = []
        self.indent_stack: List[int] = [0]
        self.bracket_stack: List[str] = []
        self.at_line_start = True

    def current(self) -> Optional[str]:
        if self.pos >= len(self.source):
            return None
        return self.source[self.pos]

    def peek(self, offset: int = 1) -> Optional[str]:
        idx = self.pos + offset
        if idx >= len(self.source):
            return None
        return self.source[idx]

    def advance(self) -> Optional[str]:
        ch = self.current()
        if ch is None:
            return None
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def read_number(self) -> Token:
        start_col = self.col
        num_str = ""
        is_float = False
        if self.current() == ".":
            is_float = True
            num_str += self.advance()
        while self.current() is not None and (self.current().isdigit() or self.current() in (".", "_")):
            if self.current() == "_":
                if not num_str or num_str.endswith(".") or not (self.peek() is not None and self.peek().isdigit()):
                    break
                self.advance()
                continue
            if self.current() == ".":
                if is_float or not (self.peek() is not None and self.peek().isdigit()):
                    break
                is_float = True
            num_str += self.advance()
        if self.current() in ("e", "E"):
            nxt = self.peek()
            if (nxt is not None and nxt.isdigit()) or (nxt in ("+", "-") and self.peek(2) is not None and self.peek(2).isdigit()):
                is_float = True
                num_str += self.advance()
                if self.current() in ("+", "-"):
                    num_str += self.advance()
                while self.current() is not None and (self.current().isdigit() or self.current() == "_"):
                    if self.current() == "_":
                        if not (self.peek() is not None and self.peek().isdigit()):
                            break
                        self.advance()
                        continue
                    num_str += self.advance()
        val = float(num_str) if is_float else int(num_str)
        return Token("NUMBER", val, self.line, start_col)

    def read_string(self, quote: str) -> Token:
        start_line, start_col = self.line, self.col
        self.advance()
        chars = []
        while self.current() is not None and self.current() != quote:
            ch = self.advance()
            if ch == "\\":
                nxt = self.advance()
                if nxt is None:
                    raise LexerError("Unterminated escape sequence", start_line, start_col)
                escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
                chars.append(escapes.get(nxt, nxt))
            else:
                chars.append(ch)
        if self.current() != quote:
            raise LexerError("Unterminated string literal", start_line, start_col)
        self.advance()
        return Token("STRING", "".join(chars), start_line, start_col)

    def read_identifier(self) -> Token:
        start_col = self.col
        ident = ""
        while self.current() is not None and (self.current().isalnum() or self.current() == "_"):
            ident += self.advance()
        if ident in KEYWORDS:
            ttype = KEYWORDS[ident]
            if ttype == "BOOL":
                return Token("BOOL", ident == "sahi", self.line, start_col)
            if ttype == "KHALI":
                return Token("KHALI", None, self.line, start_col)
            return Token(ttype, ident, self.line, start_col)
        return Token("IDENT", ident, self.line, start_col)

    def tokenize(self) -> List[Token]:
        while self.current() is not None:
            if self.at_line_start and len(self.bracket_stack) == 0:
                # Measure indentation
                indent = 0
                while self.current() in (" ", "\t"):
                    ch = self.advance()
                    indent += 4 if ch == "\t" else 1

                # Skip blank lines and comment-only lines
                if self.current() == "\n":
                    self.advance()
                    continue
                if self.current() == "#" or (self.current() == "/" and self.peek() == "/"):
                    while self.current() is not None and self.current() != "\n":
                        self.advance()
                    if self.current() == "\n":
                        self.advance()
                    continue
                if self.current() is None:
                    break

                cur_indent = self.indent_stack[-1]
                if indent > cur_indent:
                    self.indent_stack.append(indent)
                    self.tokens.append(Token("INDENT", indent, self.line, 1))
                elif indent < cur_indent:
                    while indent < self.indent_stack[-1]:
                        self.indent_stack.pop()
                        self.tokens.append(Token("DEDENT", indent, self.line, 1))
                    if indent != self.indent_stack[-1]:
                        raise LexerError("Inconsistent indentation", self.line, 1)

                self.at_line_start = False

            # Skip inline whitespace
            while self.current() in (" ", "\t"):
                self.advance()

            ch = self.current()
            if ch is None:
                break

            # Comments
            if ch == "#" or (ch == "/" and self.peek() == "/"):
                while self.current() is not None and self.current() != "\n":
                    self.advance()
                continue

            if ch == "\n":
                line, col = self.line, self.col
                self.advance()
                if len(self.bracket_stack) == 0:
                    if self.tokens and self.tokens[-1].type != "NEWLINE":
                        self.tokens.append(Token("NEWLINE", "\\n", line, col))
                    self.at_line_start = True
                continue

            if ch.isdigit() or (ch == "." and self.peek() is not None and self.peek().isdigit()):
                self.tokens.append(self.read_number())
                continue

            if ch == "f" and self.peek() in ('"', "'"):
                self.advance()
                tok = self.read_string(self.current())
                self.tokens.append(Token("FSTRING", tok.value, tok.line, tok.col - 1))
                continue

            if ch in ('"', "'"):
                self.tokens.append(self.read_string(ch))
                continue

            if ch.isalpha() or ch == "_":
                self.tokens.append(self.read_identifier())
                continue

            line, col = self.line, self.col
            nxt = self.peek()
            two_char = (ch + nxt) if nxt else ""
            two_char_map = {
                "==": "EQ",
                "!=": "NEQ",
                "<=": "LTE",
                ">=": "GTE",
                "**": "POW",
                "+=": "PLUSEQ",
                "-=": "MINUSEQ",
                "*=": "MULEQ",
                "/=": "DIVEQ",
            }
            if two_char in two_char_map:
                self.advance()
                self.advance()
                self.tokens.append(Token(two_char_map[two_char], two_char, line, col))
                continue

            if ch in ("(", "[", "{"):
                self.bracket_stack.append(ch)
            elif ch in (")", "]", "}"):
                expected_open = {")": "(", "]": "[", "}": "{"}[ch]
                if not self.bracket_stack or self.bracket_stack[-1] != expected_open:
                    raise LexerError(f"Mismatched or unmatched closing bracket '{ch}'", line, col)
                self.bracket_stack.pop()

            one_char_map = {
                "+": "PLUS",
                "-": "MINUS",
                "*": "MUL",
                "/": "DIV",
                "%": "MOD",
                "@": "MATMUL",
                "=": "ASSIGN",
                "<": "LT",
                ">": "GT",
                "(": "LPAREN",
                ")": "RPAREN",
                "{": "LBRACE",
                "}": "RBRACE",
                "[": "LBRACKET",
                "]": "RBRACKET",
                ",": "COMMA",
                ":": "COLON",
                ".": "DOT",
            }
            if ch in one_char_map:
                self.advance()
                self.tokens.append(Token(one_char_map[ch], ch, line, col))
                continue

            raise LexerError(f"Unexpected character '{ch}'", line, col)

        if self.tokens and self.tokens[-1].type not in ("NEWLINE", "DEDENT"):
            self.tokens.append(Token("NEWLINE", "\\n", self.line, self.col))

        while len(self.indent_stack) > 1:
            self.indent_stack.pop()
            self.tokens.append(Token("DEDENT", 0, self.line, self.col))

        self.tokens.append(Token("EOF", None, self.line, self.col))
        return self.tokens
