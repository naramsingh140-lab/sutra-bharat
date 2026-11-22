"""C-Sutra AOT Native Compiler: Transpiles Sutra Hinglish AST -> C11 -> Native Machine Code Binary."""

import os
import shutil
import subprocess
import tempfile
from typing import List, Set

from . import ast_nodes as ast
from .lexer import Lexer
from .parser import Parser


class CSutraCompileError(Exception):
    pass


class CSutraTranspiler:
    def __init__(self):
        self.funcs: List[str] = []
        self.declared_vars: List[Set[str]] = [set()]
        self._tmp_id = 0

    def _fresh(self, prefix: str = "_cs_t") -> str:
        self._tmp_id += 1
        return f"{prefix}{self._tmp_id}"

    def _c_str(self, s: str) -> str:
        esc = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return f'"{esc}"'

    def _is_declared(self, name: str) -> bool:
        return any(name in scope for scope in reversed(self.declared_vars))

    def _declare(self, name: str) -> None:
        self.declared_vars[-1].add(name)

    def emit_expr(self, node: ast.Node) -> str:
        if isinstance(node, ast.NumberLit):
            return f"cs_num({float(node.value)!r})"
        if isinstance(node, ast.StringLit):
            return f"cs_str({self._c_str(node.value)})"
        if isinstance(node, ast.BoolLit):
            return f"cs_bool({1 if node.value else 0})"
        if isinstance(node, ast.NoneLit):
            return "cs_null()"
        if isinstance(node, ast.Identifier):
            return f"v_{node.name}"
        if isinstance(node, ast.TernaryExpr):
            return f"(cs_truthy({self.emit_expr(node.condition)}) ? {self.emit_expr(node.true_expr)} : {self.emit_expr(node.false_expr)})"
        if isinstance(node, ast.DictLit):
            n = len(node.pairs)
            if n == 0:
                return "cs_dict_new(0)"
            args = ", ".join(f"{self.emit_expr(k)}, {self.emit_expr(v)}" for k, v in node.pairs)
            return f"cs_dict_new({n}, {args})"
        if isinstance(node, ast.MemberExpr):
            return f"cs_dict_get({self.emit_expr(node.obj)}, {self._c_str(node.member)})"
        if isinstance(node, ast.ListLit):
            n = len(node.elements)
            if n == 0:
                return "cs_list_new(0)"
            args = ", ".join(self.emit_expr(e) for e in node.elements)
            return f"cs_list_new({n}, {args})"
        if isinstance(node, ast.UnaryOp):
            op_expr = self.emit_expr(node.operand)
            if node.op == "-":
                return f"cs_sub(cs_num(0), {op_expr})"
            if node.op == "+":
                return op_expr
            return f"cs_bool(!cs_truthy({op_expr}))"
        if isinstance(node, ast.BinaryOp):
            if node.op == "and":
                return f"cs_bool(cs_truthy({self.emit_expr(node.left)}) && cs_truthy({self.emit_expr(node.right)}))"
            if node.op == "or":
                return f"cs_bool(cs_truthy({self.emit_expr(node.left)}) || cs_truthy({self.emit_expr(node.right)}))"
            l = self.emit_expr(node.left)
            r = self.emit_expr(node.right)
            op_map = {
                "+": "cs_add", "-": "cs_sub", "*": "cs_mul", "/": "cs_div",
                "%": "cs_mod", "**": "cs_pow", "==": "cs_eq", "!=": "cs_neq",
                "<": "cs_lt", "<=": "cs_lte", ">": "cs_gt", ">=": "cs_gte",
            }
            if node.op in op_map:
                return f"{op_map[node.op]}({l}, {r})"
            raise CSutraCompileError(f"Unsupported binary operator '{node.op}' in C-Sutra")
        if isinstance(node, ast.IndexExpr):
            return f"cs_index({self.emit_expr(node.obj)}, {self.emit_expr(node.index)})"
        if isinstance(node, ast.CallExpr):
            if isinstance(node.callee, ast.MemberExpr):
                m = node.callee.member
                o_c = self.emit_expr(node.callee.obj)
                if m == "append" and len(node.args) == 1:
                    return f"(cs_list_append({o_c}, {self.emit_expr(node.args[0])}), cs_null())"
                if m == "upper" and len(node.args) == 0:
                    return f"cs_str_upper({o_c})"
                if m == "lower" and len(node.args) == 0:
                    return f"cs_str_lower({o_c})"
                if m == "strip" and len(node.args) == 0:
                    return f"cs_str_strip({o_c})"
            if False:
                return f"(cs_list_append({self.emit_expr(node.callee.obj)}, {self.emit_expr(node.args[0])}), cs_null())"
            if isinstance(node.callee, ast.Identifier):
                nm = node.callee.name
                args = [self.emit_expr(a) for a in node.args]
                if nm == "ginti":
                    if len(args) == 1:
                        return f"cs_ginti1({args[0]})"
                    if len(args) == 2:
                        return f"cs_ginti2({args[0]}, {args[1]})"
                if nm == "lambai" and len(args) == 1:
                    return f"cs_lambai({args[0]})"
                if nm == "purn_bhag" and len(args) == 2:
                    return f"cs_purn_bhag({args[0]}, {args[1]})"
                if nm == "rupaye" and len(args) == 1:
                    return f"cs_rupaye({args[0]})"
                return f"fn_{nm}({', '.join(args)})"
        raise CSutraCompileError(f"Expression '{type(node).__name__}' is not yet supported in C-Sutra native compile mode")

    def emit_block(self, stmts: List[ast.Node], indent: str = "    ") -> str:
        lines: List[str] = []
        for s in stmts:
            lines.append(self.emit_stmt(s, indent))
        return "\n".join(lines)

    def emit_stmt(self, node: ast.Node, indent: str = "    ") -> str:
        if isinstance(node, ast.VarDecl):
            expr = self.emit_expr(node.value)
            if self._is_declared(node.name):
                return f"{indent}v_{node.name} = {expr};"
            self._declare(node.name)
            return f"{indent}CsVal v_{node.name} = {expr};"
        if isinstance(node, ast.AssignStmt):
            if isinstance(node.target, ast.Identifier):
                nm = node.target.name
                rhs = self.emit_expr(node.value)
                op_map = {"+=": "cs_add", "-=": "cs_sub", "*=": "cs_mul", "/=": "cs_div"}
                if node.op in op_map:
                    rhs = f"{op_map[node.op]}(v_{nm}, {rhs})"
                if not self._is_declared(nm):
                    self._declare(nm)
                    return f"{indent}CsVal v_{nm} = {rhs};"
                return f"{indent}v_{nm} = {rhs};"
            if isinstance(node.target, ast.IndexExpr):
                return f"{indent}cs_dict_set({self.emit_expr(node.target.obj)}, {self.emit_expr(node.target.index)}, {self.emit_expr(node.value)});"
            raise CSutraCompileError("Only variable/dict assignment is supported in C-Sutra native mode")
        if isinstance(node, ast.PrintStmt):
            n = len(node.expressions)
            if n == 0:
                return f'{indent}puts("");'
            args = ", ".join(self.emit_expr(e) for e in node.expressions)
            return f"{indent}cs_dikhao({n}, {args});"
        if isinstance(node, ast.IfStmt):
            out = []
            for idx, (cond, body) in enumerate(node.cases):
                kw = "if" if idx == 0 else "else if"
                out.append(f"{indent}{kw} (cs_truthy({self.emit_expr(cond)})) {{")
                out.append(self.emit_block(body, indent + "    "))
                out.append(f"{indent}}}")
            if node.else_body is not None:
                out.append(f"{indent}else {{")
                out.append(self.emit_block(node.else_body, indent + "    "))
                out.append(f"{indent}}}")
            return "\n".join(out)
        if isinstance(node, ast.WhileStmt):
            return f"{indent}while (cs_truthy({self.emit_expr(node.condition)})) {{\n{self.emit_block(node.body, indent + '    ')}\n{indent}}}"
        if isinstance(node, ast.ForEachStmt):
            # Fast-path native C for loop for ginti(N) or ginti(A, B)!
            if isinstance(node.iterable, ast.CallExpr) and isinstance(node.iterable.callee, ast.Identifier) and node.iterable.callee.name == "ginti":
                gargs = node.iterable.args
                if len(gargs) == 1:
                    start_c = "0"
                    stop_c = f"(long long)cs_as_num({self.emit_expr(gargs[0])})"
                elif len(gargs) == 2:
                    start_c = f"(long long)cs_as_num({self.emit_expr(gargs[0])})"
                    stop_c = f"(long long)cs_as_num({self.emit_expr(gargs[1])})"
                else:
                    start_c = None
                if start_c is not None:
                    iv = self._fresh("_cs_i")
                    stop_v = self._fresh("_cs_stop")
                    decl = f"CsVal v_{node.var_name};" if not self._is_declared(node.var_name) else ""
                    self._declare(node.var_name)
                    body_c = self.emit_block(node.body, indent + "    ")
                    return (
                        f"{indent}{{\n"
                        f"{indent}    {decl}\n"
                        f"{indent}    long long {stop_v} = {stop_c};\n"
                        f"{indent}    for (long long {iv} = {start_c}; {iv} < {stop_v}; {iv}++) {{\n"
                        f"{indent}        v_{node.var_name} = cs_num((double){iv});\n"
                        f"{body_c}\n"
                        f"{indent}    }}\n"
                        f"{indent}}}"
                    )
            lv = self._fresh("_cs_lst")
            iv = self._fresh("_cs_idx")
            decl = f"CsVal v_{node.var_name};" if not self._is_declared(node.var_name) else ""
            self._declare(node.var_name)
            body_c = self.emit_block(node.body, indent + "    ")
            return (
                f"{indent}{{\n"
                f"{indent}    {decl}\n"
                f"{indent}    CsVal {lv} = {self.emit_expr(node.iterable)};\n"
                f"{indent}    for (int {iv} = 0; {iv} < {lv}.as.list->len; {iv}++) {{\n"
                f"{indent}        v_{node.var_name} = {lv}.as.list->items[{iv}];\n"
                f"{body_c}\n"
                f"{indent}    }}\n"
                f"{indent}}}"
            )
        if isinstance(node, ast.FuncDef):
            params_c = ", ".join(f"CsVal v_{pn}" for pn, _ in node.params) or "void"
            self.declared_vars.append({pn for pn, _ in node.params})
            body_c = self.emit_block(node.body, "    ")
            self.declared_vars.pop()
            fn_code = f"static CsVal fn_{node.name}({params_c}) {{\n{body_c}\n    return cs_null();\n}}"
            self.funcs.append(fn_code)
            return ""
        if isinstance(node, ast.ReturnStmt):
            val = self.emit_expr(node.value) if node.value is not None else "cs_null()"
            return f"{indent}return {val};"
        if isinstance(node, ast.BreakStmt):
            return f"{indent}break;"
        if isinstance(node, ast.ContinueStmt):
            return f"{indent}continue;"
        if isinstance(node, ast.TryCatchStmt):
            tc = self.emit_block(node.try_body, indent + "        ")
            cc = self.emit_block(node.catch_body, indent + "        ")
            fc = self.emit_block(node.finally_body or [], indent + "    ")
            err_decl = f"{indent}        CsVal v_{node.err_name} = cs_str(cs_err_msg);" if node.err_name else ""
            if node.err_name:
                self._declare(node.err_name)
            return (
                f"{indent}{{\n"
                f"{indent}    int _prev = cs_err_active; cs_err_active = 1;\n"
                f"{indent}    if (setjmp(cs_err_jmp) == 0) {{\n{tc}\n{indent}    }} else {{\n{err_decl}\n{cc}\n{indent}    }}\n"
                f"{indent}    cs_err_active = _prev;\n"
                f"{fc}\n"
                f"{indent}}}"
            )
        if isinstance(node, ast.ExprStmt):
            return f"{indent}(void)({self.emit_expr(node.expr)});"
        raise CSutraCompileError(f"Statement '{type(node).__name__}' is not yet supported in C-Sutra native compile mode")

    def transpile(self, source: str) -> str:
        tokens = Lexer(source).tokenize()
        program = Parser(tokens).parse()
        # Forward-declare user functions for recursion
        fwd_decls = []
        top_stmts = []
        for st in program.statements:
            if isinstance(st, ast.FuncDef):
                params_c = ", ".join(f"CsVal v_{pn}" for pn, _ in st.params) or "void"
                fwd_decls.append(f"static CsVal fn_{st.name}({params_c});")
            top_stmts.append(st)
        main_body = self.emit_block(top_stmts, "    ")
        parts = [
            '#include "csutra_runtime.h"',
            "",
            "\n".join(fwd_decls),
            "",
            "\n\n".join(self.funcs),
            "",
            "int main(void) {",
            main_body,
            "    return 0;",
            "}",
        ]
        return "\n".join(parts)


def compile_to_native_binary(source: str, output_binary: str) -> str:
    """Transpile Sutra source to C11 and compile to a standalone native binary via gcc/clang."""
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        raise CSutraCompileError("C compiler (gcc/clang) not found on PATH. Install MinGW/GCC/Xcode CLI first.")
    c_code = CSutraTranspiler().transpile(source)
    runtime_dir = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmpdir:
        c_path = os.path.join(tmpdir, "sutra_prog.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        out_abs = os.path.abspath(output_binary)
        cmd = [cc, "-std=c11", "-O2", f"-I{runtime_dir}", c_path, "-o", out_abs, "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise CSutraCompileError(f"C compilation failed:\n{proc.stderr}")
    return out_abs
