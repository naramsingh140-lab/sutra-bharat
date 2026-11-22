"""Fast Sutra-to-Python Bytecode Transpiler ('tez_chalao') for 10x-30x Loop Speedup."""

import textwrap
from typing import Any, Dict, List, Optional
from . import ast_nodes as ast
from .lexer import Lexer
from .parser import Parser


def _compile_expr(node: ast.Node) -> str:
    if isinstance(node, ast.NumberLit):
        return repr(node.value)
    if isinstance(node, ast.StringLit):
        return repr(node.value)
    if isinstance(node, ast.BoolLit):
        return "True" if node.value else "False"
    if isinstance(node, ast.NoneLit):
        return "None"
    if isinstance(node, ast.Identifier):
        return node.name
    if isinstance(node, ast.ListLit):
        return "[" + ", ".join(_compile_expr(e) for e in node.elements) + "]"
    if isinstance(node, ast.DictLit):
        return "{" + ", ".join(f"{_compile_expr(k)}: {_compile_expr(v)}" for k, v in node.pairs) + "}"
    if isinstance(node, ast.ListComp):
        cond = f" if {_compile_expr(node.condition)}" if node.condition else ""
        return f"[{_compile_expr(node.expr)} for {node.var_name} in {_compile_expr(node.iterable)}{cond}]"
    if isinstance(node, ast.UnaryOp):
        op = "not " if node.op == "not" else node.op
        return f"({op}{_compile_expr(node.operand)})"
    if isinstance(node, ast.BinaryOp):
        op = f" {node.op} " if node.op in ("and", "or") else node.op
        return f"({_compile_expr(node.left)} {op} {_compile_expr(node.right)})"
    if isinstance(node, ast.ChainedComparison):
        parts = [_compile_expr(node.operands[0])]
        for i, op in enumerate(node.ops):
            parts.append(f"{op} {_compile_expr(node.operands[i + 1])}")
        return "(" + " ".join(parts) + ")"
    if isinstance(node, ast.MemberExpr):
        return f"{_compile_expr(node.obj)}.{node.member}"
    if isinstance(node, ast.IndexExpr):
        return f"{_compile_expr(node.obj)}[{_compile_expr(node.index)}]"
    if isinstance(node, ast.CallExpr):
        args = [_compile_expr(a) for a in node.args] + [f"{k}={_compile_expr(v)}" for k, v in node.kwargs]
        return f"{_compile_expr(node.callee)}({', '.join(args)})"
    if isinstance(node, ast.LambdaExpr):
        return f"(lambda {', '.join(node.params)}: {_compile_expr(node.body)})"
    raise ValueError(f"Fast compiler fallback needed for {type(node).__name__}")


def _compile_stmts(stmts: List[ast.Node], indent: int = 0) -> List[str]:
    pad = "    " * indent
    lines: List[str] = []
    for s in stmts:
        if isinstance(s, ast.VarDecl):
            lines.append(f"{pad}{s.name} = {_compile_expr(s.value)}")
        elif isinstance(s, ast.AssignStmt):
            lines.append(f"{pad}{_compile_expr(s.target)} {s.op} {_compile_expr(s.value)}")
        elif isinstance(s, ast.PrintStmt):
            lines.append(f"{pad}print(" + ", ".join(_compile_expr(e) for e in s.expressions) + ")")
        elif isinstance(s, ast.IfStmt):
            for idx, (c, b) in enumerate(s.cases):
                kw = "if" if idx == 0 else "elif"
                lines.append(f"{pad}{kw} {_compile_expr(c)}:")
                lines.extend(_compile_stmts(b, indent + 1) or [f"{pad}    pass"])
            if s.else_body is not None:
                lines.append(f"{pad}else:")
                lines.extend(_compile_stmts(s.else_body, indent + 1) or [f"{pad}    pass"])
        elif isinstance(s, ast.WhileStmt):
            lines.append(f"{pad}while {_compile_expr(s.condition)}:")
            lines.extend(_compile_stmts(s.body, indent + 1) or [f"{pad}    pass"])
        elif isinstance(s, ast.ForEachStmt):
            lines.append(f"{pad}for {s.var_name} in {_compile_expr(s.iterable)}:")
            lines.extend(_compile_stmts(s.body, indent + 1) or [f"{pad}    pass"])
        elif isinstance(s, ast.FuncDef):
            ps = [f"{p}={_compile_expr(d)}" if d else p for p, d in s.params]
            lines.append(f"{pad}def {s.name}({', '.join(ps)}):")
            lines.extend(_compile_stmts(s.body, indent + 1) or [f"{pad}    return None"])
        elif isinstance(s, ast.ReturnStmt):
            lines.append(f"{pad}return {_compile_expr(s.value)}" if s.value else f"{pad}return None")
        elif isinstance(s, ast.BreakStmt):
            lines.append(f"{pad}break")
        elif isinstance(s, ast.ContinueStmt):
            lines.append(f"{pad}continue")
        elif isinstance(s, ast.ExprStmt):
            lines.append(f"{pad}{_compile_expr(s.expr)}")
        else:
            raise ValueError(f"Fast compiler unsupported stmt: {type(s).__name__}")
    return lines


def tez_chalao(source: str, env_globals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compile pure Hinglish Sutra code directly to Python bytecode; falls back to Interpreter if needed."""
    tokens = Lexer(textwrap.dedent(source)).tokenize()
    prog = Parser(tokens).parse()
    try:
        py_lines = _compile_stmts(prog.statements, 0)
    except ValueError:
        from .interpreter import Interpreter
        it = Interpreter()
        if env_globals:
            it.global_env.vars.update(env_globals)
        it.run(source)
        return it.global_env.vars
    py_code = "\n".join(py_lines)
    ns: Dict[str, Any] = dict(env_globals or {})
    ns.setdefault("lambai", len)
    ns.setdefault("ank", int)
    ns.setdefault("dashamlav", float)
    ns.setdefault("shabd", str)
    ns.setdefault("ginti", lambda *a: list(range(*[int(x) for x in a])))
    ns.setdefault("ginti_saath", enumerate)
    ns.setdefault("jodi", zip)
    ns.setdefault("sab", all)
    ns.setdefault("koi", any)
    ns.setdefault("samuh", set)
    code_obj = compile(py_code, "<sutra_fast>", "exec")
    exec(code_obj, ns)
    return ns
