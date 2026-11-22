"""C-Sutra Turbo Bytecode Compiler: Transpiles Sutra AST -> Python Source -> CPython Bytecode."""

from typing import List

from . import ast_nodes as ast
from .lexer import Lexer
from .parser import Parser


class TurboUnsupported(Exception):
    pass


class SutraToPythonTranspiler:
    def emit_expr(self, n: ast.Node) -> str:
        if isinstance(n, ast.NumberLit):
            return repr(n.value)
        if isinstance(n, ast.StringLit):
            return repr(n.value)
        if isinstance(n, ast.BoolLit):
            return "True" if n.value else "False"
        if isinstance(n, ast.NoneLit):
            return "None"
        if isinstance(n, ast.FStringLit):
            return f"f{repr(n.template)}"
        if isinstance(n, ast.Identifier):
            return n.name
        if isinstance(n, ast.ListLit):
            return "[" + ", ".join(self.emit_expr(e) for e in n.elements) + "]"
        if isinstance(n, ast.DictLit):
            return "{" + ", ".join(f"{self.emit_expr(k)}: {self.emit_expr(v)}" for k, v in n.pairs) + "}"
        if isinstance(n, ast.ListComp):
            cond = f" if {self.emit_expr(n.condition)}" if n.condition else ""
            return f"[{self.emit_expr(n.expr)} for {n.var_name} in {self.emit_expr(n.iterable)}{cond}]"
        if isinstance(n, ast.DictComp):
            cond = f" if {self.emit_expr(n.condition)}" if n.condition else ""
            return f"{{{self.emit_expr(n.key_expr)}: {self.emit_expr(n.val_expr)} for {n.var_name} in {self.emit_expr(n.iterable)}{cond}}}"
        if isinstance(n, ast.LambdaExpr):
            return f"(lambda {', '.join(n.params)}: {self.emit_expr(n.body)})"
        if isinstance(n, ast.TernaryExpr):
            return f"({self.emit_expr(n.true_expr)} if {self.emit_expr(n.condition)} else {self.emit_expr(n.false_expr)})"
        if isinstance(n, ast.UnaryOp):
            op = "not " if n.op == "not" else n.op
            return f"({op}{self.emit_expr(n.operand)})"
        if isinstance(n, ast.BinaryOp):
            return f"({self.emit_expr(n.left)} {n.op} {self.emit_expr(n.right)})"
        if isinstance(n, ast.ChainedComparison):
            parts = [self.emit_expr(n.operands[0])]
            for op, opnd in zip(n.ops, n.operands[1:]):
                parts.append(f"{op} {self.emit_expr(opnd)}")
            return "(" + " ".join(parts) + ")"
        if isinstance(n, ast.MemberExpr):
            return f"{self.emit_expr(n.obj)}.{n.member}"
        if isinstance(n, ast.IndexExpr):
            return f"{self.emit_expr(n.obj)}[{self.emit_expr(n.index)}]"
        if isinstance(n, ast.SliceExpr):
            st = self.emit_expr(n.start) if n.start else ""
            sp = self.emit_expr(n.stop) if n.stop else ""
            stp = f":{self.emit_expr(n.step)}" if n.step else ""
            return f"{self.emit_expr(n.obj)}[{st}:{sp}{stp}]"
        if isinstance(n, ast.StarArg):
            return f"*{self.emit_expr(n.expr)}"
        if isinstance(n, ast.KwStarArg):
            return f"**{self.emit_expr(n.expr)}"
        if isinstance(n, ast.CallExpr):
            args = [self.emit_expr(a) for a in n.args]
            kwargs = [f"{k}={self.emit_expr(v)}" for k, v in n.kwargs]
            return f"{self.emit_expr(n.callee)}({', '.join(args + kwargs)})"
        raise TurboUnsupported(f"Unsupported expr: {type(n).__name__}")

    def emit_block(self, stmts: List[ast.Node], ind: str = "") -> List[str]:
        if not stmts:
            return [ind + "pass"]
        lines: List[str] = []
        for s in stmts:
            lines.extend(self.emit_stmt(s, ind))
        return lines

    def emit_stmt(self, s: ast.Node, ind: str = "") -> List[str]:
        if isinstance(s, ast.VarDecl):
            return [f"{ind}{s.name} = {self.emit_expr(s.value)}"]
        if isinstance(s, ast.UnpackVarDecl):
            return [f"{ind}{', '.join(s.names)} = {self.emit_expr(s.value)}"]
        if isinstance(s, ast.AssignStmt):
            return [f"{ind}{self.emit_expr(s.target)} {s.op} {self.emit_expr(s.value)}"]
        if isinstance(s, ast.PrintStmt):
            return [f"{ind}dikhao({', '.join(self.emit_expr(e) for e in s.expressions)})"]
        if isinstance(s, ast.IfStmt):
            out: List[str] = []
            for idx, (c, b) in enumerate(s.cases):
                kw = "if" if idx == 0 else "elif"
                out.append(f"{ind}{kw} {self.emit_expr(c)}:")
                out.extend(self.emit_block(b, ind + "    "))
            if s.else_body is not None:
                out.append(f"{ind}else:")
                out.extend(self.emit_block(s.else_body, ind + "    "))
            return out
        if isinstance(s, ast.WhileStmt):
            return [f"{ind}while {self.emit_expr(s.condition)}:"] + self.emit_block(s.body, ind + "    ")
        if isinstance(s, ast.ForEachStmt):
            lhs = ", ".join(s.var_names) if getattr(s, "var_names", None) else s.var_name
            return [f"{ind}for {lhs} in {self.emit_expr(s.iterable)}:"] + self.emit_block(s.body, ind + "    ")
        if isinstance(s, ast.FuncDef):
            out = [f"{ind}@{self.emit_expr(d)}" for d in getattr(s, "decorators", [])]
            ps = [f"{pn}={self.emit_expr(dv)}" if dv else pn for pn, dv in s.params]
            if getattr(s, "vararg", None):
                ps.append(f"*{s.vararg}")
            if getattr(s, "kwarg", None):
                ps.append(f"**{s.kwarg}")
            out.append(f"{ind}def {s.name}({', '.join(ps)}):")
            out.extend(self.emit_block(s.body, ind + "    "))
            return out
        if isinstance(s, ast.ClassDef):
            par = f"({s.parent})" if s.parent else ""
            out = [f"{ind}class {s.name}{par}:"]
            if not s.methods:
                out.append(f"{ind}    pass")
            for m in s.methods:
                ps = [f"{pn}={self.emit_expr(dv)}" if dv else pn for pn, dv in m.params]
                out.append(f"{ind}    def {m.name}({', '.join(ps)}):")
                out.extend(self.emit_block(m.body, ind + "        "))
            return out
        if isinstance(s, ast.ReturnStmt):
            return [f"{ind}return {self.emit_expr(s.value)}" if s.value else f"{ind}return"]
        if isinstance(s, ast.YieldStmt):
            return [f"{ind}yield {self.emit_expr(s.value)}" if s.value else f"{ind}yield"]
        if isinstance(s, ast.BreakStmt):
            return [f"{ind}break"]
        if isinstance(s, ast.ContinueStmt):
            return [f"{ind}continue"]
        if isinstance(s, ast.PassStmt):
            return [f"{ind}pass"]
        if isinstance(s, ast.AssertStmt):
            msg = f", {self.emit_expr(s.message)}" if s.message else ""
            return [f"{ind}assert {self.emit_expr(s.condition)}{msg}"]
        if isinstance(s, ast.DelStmt):
            return [f"{ind}del {self.emit_expr(s.target)}"]
        if isinstance(s, ast.GlobalStmt):
            return [f"{ind}global {', '.join(s.names)}"]
        if isinstance(s, ast.RaiseStmt):
            return [f"{ind}raise RuntimeError({self.emit_expr(s.value)})" if s.value else f"{ind}raise"]
        if isinstance(s, ast.WithStmt):
            as_part = f" as {s.var_name}" if s.var_name else ""
            return [f"{ind}with {self.emit_expr(s.expr)}{as_part}:"] + self.emit_block(s.body, ind + "    ")
        if isinstance(s, ast.TryCatchStmt):
            out = [f"{ind}try:"] + self.emit_block(s.try_body, ind + "    ")
            if s.catch_body:
                as_e = f" as {s.err_name}" if s.err_name else ""
                out.append(f"{ind}except Exception{as_e}:")
                out.extend(self.emit_block(s.catch_body, ind + "    "))
            if getattr(s, "finally_body", None):
                out.append(f"{ind}finally:")
                out.extend(self.emit_block(s.finally_body, ind + "    "))
            return out
        if isinstance(s, ast.ExprStmt):
            return [f"{ind}{self.emit_expr(s.expr)}"]
        raise TurboUnsupported(f"Unsupported stmt: {type(s).__name__}")

    def transpile(self, source: str) -> str:
        prog = Parser(Lexer(source).tokenize()).parse()
        return "\n".join(self.emit_block(prog.statements, ""))


def _turbo_fmt(v):
    if v is True: return "sahi"
    if v is False: return "galat"
    if v is None: return "khali"
    return v


def run_turbo(source: str, env_vars: dict) -> dict:
    env_vars.setdefault("dikhao", lambda *a: print(*[_turbo_fmt(x) for x in a]))
    py_code = SutraToPythonTranspiler().transpile(source)
    code_obj = compile(py_code, "<sutra_turbo>", "exec")
    exec(code_obj, env_vars)
    return env_vars
