"""Static Linter & Error Checker (`sutra check`) for Sutra v10.0."""

from typing import Dict, List, Set

from . import ast_nodes as ast
from .lexer import Lexer
from .parser import Parser


BUILTIN_NAMES: Set[str] = {
    "dikhao", "ginti", "lambai", "shabd", "ank", "dashamlav", "purn_bhag", "floor_div",
    "samuh", "type", "sorted", "enumerate", "map", "filter", "zip", "open", "isinstance", "min", "max", "sum", "abs", "round", "chr", "ord", "hex", "bin", "sab", "koi", "jodo", "jodi", "ginti_saath", "chhanto_list", "badlo_list",
    "rupaye", "gst_jodo", "gst_nikalo", "emi_hisab", "shabdon_mein", "pin_check", "phone_check",
    "agla", "chalao_asinc", "ek_saath", "asinc_ruko", "tez_chalao", "py_laao",
    "tensor", "gpu_check", "Linear", "Conv2d", "MaxPool2d", "Flatten", "SelfAttention",
    "ReLU", "Sigmoid", "Tanh", "Softmax", "model_banao", "SGD", "Adam", "mse_loss",
    "cross_entropy_loss", "train_karo", "andaaza", "sachai", "model_bachao", "model_uthao", "batch_banao",
    "data_lo", "csv_lo", "khata_kholo", "talika_banao", "gyan_banao", "excel_likho", "excel_padho",
    "pdf_padho", "pdf_jodo", "html_se_nikalo", "html_links", "html_text", "hash_karo",
    "password_banao", "password_jaanch", "token_banao", "web_app_banao",
    "photo_lo", "photo_bachao", "photo_badlo", "graphic_banao", "video_se_frames", "frames_se_video",
    "samay_abhi", "chalo_dheere", "file_likho", "file_padho", "file_hai", "folder_files",
    "json_padho", "json_likho", "graph_banao", "text_saaf", "shabd_ginti", "bhavna_jaanch",
    "awaz_banao", "awaz_lo", "llm_banao", "agent_banao", "api_chalu",
    "khoj_milao", "khoj_sab_nikalo", "khoj_badlo", "system_platform", "system_cpu_count", "system_env_lo",
}


def check_sutra_source(source: str) -> Dict[str, List[str]]:
    """Run static syntax, undefined-name, and unused-variable checks on Sutra source."""
    errors: List[str] = []
    warnings: List[str] = []
    try:
        tokens = Lexer(source).tokenize()
        prog = Parser(tokens).parse()
    except Exception as e:
        return {"errors": [str(e)], "warnings": []}

    scopes: List[Set[str]] = [set(BUILTIN_NAMES)]
    assigned_pos: Dict[str, int] = {}
    used_vars: Set[str] = set()

    def is_def(name: str) -> bool:
        return any(name in s for s in reversed(scopes))

    def walk_expr(n: ast.Node) -> None:
        if n is None:
            return
        if isinstance(n, ast.Identifier):
            used_vars.add(n.name)
            if not is_def(n.name):
                errors.append(f"Line {n.line}: Undefined variable '{n.name}'")
        elif isinstance(n, ast.BinaryOp):
            walk_expr(n.left); walk_expr(n.right)
        elif isinstance(n, ast.UnaryOp):
            walk_expr(n.operand)
        elif isinstance(n, ast.ChainedComparison):
            for opnd in n.operands:
                walk_expr(opnd)
        elif isinstance(n, ast.CallExpr):
            walk_expr(n.callee)
            for a in n.args:
                walk_expr(a)
            for _, v in n.kwargs:
                walk_expr(v)
        elif isinstance(n, ast.MemberExpr):
            walk_expr(n.obj)
        elif isinstance(n, ast.IndexExpr):
            walk_expr(n.obj); walk_expr(n.index)
        elif isinstance(n, ast.SliceExpr):
            walk_expr(n.obj); walk_expr(n.start); walk_expr(n.stop); walk_expr(n.step)
        elif isinstance(n, ast.ListLit):
            for el in n.elements:
                walk_expr(el)
        elif isinstance(n, ast.DictLit):
            for k, v in n.pairs:
                walk_expr(k); walk_expr(v)
        elif isinstance(n, ast.ListComp):
            walk_expr(n.iterable)
            scopes.append({n.var_name})
            walk_expr(n.expr)
            if n.condition:
                walk_expr(n.condition)
            scopes.pop()
        elif isinstance(n, ast.DictComp):
            walk_expr(n.iterable)
            scopes.append({n.var_name})
            walk_expr(n.key_expr); walk_expr(n.val_expr)
            if n.condition:
                walk_expr(n.condition)
            scopes.pop()
        elif isinstance(n, ast.LambdaExpr):
            scopes.append(set(n.params))
            walk_expr(n.body)
            scopes.pop()
        elif isinstance(n, ast.AwaitExpr):
            walk_expr(n.expr)
        elif isinstance(n, (ast.StarArg, ast.KwStarArg)):
            walk_expr(n.expr)
        elif isinstance(n, ast.TernaryExpr):
            walk_expr(n.true_expr); walk_expr(n.condition); walk_expr(n.false_expr)

    def walk_block(stmts: List[ast.Node]) -> None:
        for s in stmts:
            if isinstance(s, ast.VarDecl):
                walk_expr(s.value)
                scopes[-1].add(s.name)
                assigned_pos.setdefault(s.name, s.line)
            elif isinstance(s, ast.AssignStmt):
                walk_expr(s.value)
                if isinstance(s.target, ast.Identifier):
                    scopes[-1].add(s.target.name)
                else:
                    walk_expr(s.target)
            elif isinstance(s, ast.PrintStmt):
                for e in s.expressions:
                    walk_expr(e)
            elif isinstance(s, ast.IfStmt):
                for c, b in s.cases:
                    walk_expr(c); walk_block(b)
                if s.else_body:
                    walk_block(s.else_body)
            elif isinstance(s, ast.WhileStmt):
                walk_expr(s.condition); walk_block(s.body)
            elif isinstance(s, ast.ForEachStmt):
                walk_expr(s.iterable)
                if s.var_names:
                    for vn in s.var_names:
                        scopes[-1].add(vn)
                else:
                    scopes[-1].add(s.var_name)
                walk_block(s.body)
            elif isinstance(s, (ast.FuncDef, ast.AsyncFuncDef)):
                scopes[-1].add(s.name)
                scopes.append({pn for pn, _ in s.params})
                for _, dval in s.params:
                    if dval:
                        walk_expr(dval)
                walk_block(s.body)
                scopes.pop()
            elif isinstance(s, ast.ClassDef):
                if s.parent and not is_def(s.parent):
                    errors.append(f"Line {s.line}: Undefined parent class '{s.parent}'")
                scopes[-1].add(s.name)
                for m in s.methods:
                    scopes.append({pn for pn, _ in m.params})
                    walk_block(m.body)
                    scopes.pop()
            elif isinstance(s, ast.ReturnStmt) and s.value:
                walk_expr(s.value)
            elif isinstance(s, ast.YieldStmt) and s.value:
                walk_expr(s.value)
            elif isinstance(s, ast.TryCatchStmt):
                walk_block(s.try_body)
                if s.catch_body:
                    if s.err_name:
                        scopes[-1].add(s.err_name)
                    walk_block(s.catch_body)
                if s.finally_body:
                    walk_block(s.finally_body)
            elif isinstance(s, ast.ImportStmt):
                alias = s.alias or (s.module_name[3:].split(".")[-1] if s.module_name.startswith("py:") else s.module_name)
                scopes[-1].add(alias)
            elif isinstance(s, ast.AssertStmt):
                walk_expr(s.condition)
                if s.message: walk_expr(s.message)
            elif isinstance(s, ast.DelStmt):
                walk_expr(s.target)
            elif isinstance(s, ast.GlobalStmt):
                for nm in s.names: scopes[-1].add(nm)
            elif isinstance(s, ast.ExprStmt):
                walk_expr(s.expr)

    walk_block(prog.statements)
    for var_name, ln in assigned_pos.items():
        if var_name not in used_vars and not var_name.startswith("_"):
            warnings.append(f"Line {ln}: Variable '{var_name}' banaya gaya par use nahi hua")
    return {"errors": errors, "warnings": warnings}
