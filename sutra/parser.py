"""Indentation-based Recursive-descent Parser for Sutra (No curly braces!)."""

from typing import List, Optional, Tuple
from .lexer import Token
from . import ast_nodes as ast


class ParserError(Exception):
    def __init__(self, message: str, token: Token):
        super().__init__(f"Sutra Error [<stdin>:{token.line}:{token.col}]: Syntax Error: {message} (got {token.type}: {token.value!r})")
        self.token = token


class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def current(self) -> Token:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return self.tokens[-1]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def advance(self) -> Token:
        tok = self.current()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def skip_newlines(self) -> None:
        while self.current().type == "NEWLINE":
            self.advance()

    def expect(self, ttype: str, msg: Optional[str] = None) -> Token:
        tok = self.current()
        if tok.type != ttype:
            raise ParserError(msg or f"Expected {ttype}", tok)
        return self.advance()

    def match(self, *types: str) -> bool:
        return self.current().type in types

    def parse(self) -> ast.Program:
        self.skip_newlines()
        stmts: List[ast.Node] = []
        while not self.match("EOF"):
            stmts.append(self.parse_statement())
            self.skip_newlines()
        return ast.Program(line=1, col=1, statements=stmts)

    def parse_block(self) -> List[ast.Node]:
        self.expect("COLON", "Expected ':' before indented block")
        self.expect("NEWLINE", "Expected newline after ':'")
        self.skip_newlines()
        self.expect("INDENT", "Expected indented block")
        stmts: List[ast.Node] = []
        while not self.match("DEDENT", "EOF"):
            self.skip_newlines()
            if self.match("DEDENT", "EOF"):
                break
            stmts.append(self.parse_statement())
            self.skip_newlines()
        self.expect("DEDENT", "Expected dedent at end of block")
        return stmts

    def parse_statement(self) -> ast.Node:
        tok = self.current()

        if tok.type == "MANO":
            self.advance()
            name_tok = self.expect("IDENT", "Expected variable name after 'mano'")
            if self.match("COMMA"):
                names = [str(name_tok.value)]
                while self.match("COMMA"):
                    self.advance()
                    names.append(str(self.expect("IDENT", "Expected variable name").value))
                self.expect("ASSIGN", "Expected '=' after variable names")
                val = self.parse_expression()
                return ast.UnpackVarDecl(line=tok.line, col=tok.col, names=names, value=val)
            self.expect("ASSIGN", "Expected '=' after variable name")
            val = self.parse_expression()
            return ast.VarDecl(line=tok.line, col=tok.col, name=str(name_tok.value), value=val)

        if tok.type == "DIKHAO":
            self.advance()
            if self.match("LPAREN"):
                depth = 0
                j = self.pos
                is_call_form = False
                while j < len(self.tokens):
                    tt = self.tokens[j].type
                    if tt == "LPAREN": depth += 1
                    elif tt == "RPAREN":
                        depth -= 1
                        if depth == 0:
                            nxt_t = self.tokens[j + 1].type if j + 1 < len(self.tokens) else "EOF"
                            if nxt_t in ("NEWLINE", "DEDENT", "EOF", "COLON"):
                                is_call_form = True
                            break
                    j += 1
                if is_call_form:
                    self.advance()
                    exprs: List[ast.Node] = []
                    if not self.match("RPAREN"):
                        exprs.append(self.parse_expression())
                        while self.match("COMMA"):
                            self.advance()
                            if self.match("RPAREN"):
                                break
                            exprs.append(self.parse_expression())
                    self.expect("RPAREN", "Expected ')' after dikhao arguments")
                    return ast.PrintStmt(line=tok.line, col=tok.col, expressions=exprs)
            exprs = [self.parse_expression()]
            while self.match("COMMA"):
                self.advance()
                exprs.append(self.parse_expression())
            return ast.PrintStmt(line=tok.line, col=tok.col, expressions=exprs)

        if tok.type == "AGAR":
            return self.parse_if()

        if tok.type == "KOSHISH":
            self.advance()
            try_body = self.parse_block()
            self.skip_newlines()
            catch_body: List[ast.Node] = []
            err_name = None
            finally_body: Optional[List[ast.Node]] = None
            if self.match("PAKDO"):
                self.advance()
                if self.match("IDENT"):
                    err_name = str(self.advance().value)
                catch_body = self.parse_block()
                self.skip_newlines()
                if self.match("AAKHIR"):
                    self.advance()
                    finally_body = self.parse_block()
            elif self.match("AAKHIR"):
                self.advance()
                finally_body = self.parse_block()
            else:
                self.expect("PAKDO", "Expected 'pakdo' or 'aakhir' after 'koshish' block")
            return ast.TryCatchStmt(line=tok.line, col=tok.col, try_body=try_body, err_name=err_name, catch_body=catch_body, finally_body=finally_body)

        if tok.type == "JABTAK":
            self.advance()
            cond = self.parse_expression()
            body = self.parse_block()
            return ast.WhileStmt(line=tok.line, col=tok.col, condition=cond, body=body)

        if tok.type == "HAR":
            self.advance()
            var_tok = self.expect("IDENT", "Expected loop variable name after 'har'")
            var_names = [str(var_tok.value)]
            while self.match("COMMA"):
                self.advance()
                var_names.append(str(self.expect("IDENT", "Expected variable name after ','").value))
            self.expect("MEIN", "Expected 'mein' after loop variable")
            iterable = self.parse_expression()
            body = self.parse_block()
            return ast.ForEachStmt(line=tok.line, col=tok.col, var_name=var_names[0], iterable=iterable, body=body, var_names=var_names if len(var_names) > 1 else None)

        if tok.type == "UTHAO":
            self.advance()
            if self.match("NEWLINE", "DEDENT", "EOF"):
                return ast.RaiseStmt(line=tok.line, col=tok.col, value=None)
            return ast.RaiseStmt(line=tok.line, col=tok.col, value=self.parse_expression())

        if tok.type == "SAATH":
            self.advance()
            ctx_expr = self.parse_expression()
            var_name = None
            if self.match("JAISE"):
                self.advance()
                var_name = str(self.expect("IDENT", "Expected alias variable after 'jaise'").value)
            body = self.parse_block()
            return ast.WithStmt(line=tok.line, col=tok.col, expr=ctx_expr, var_name=var_name, body=body)

        if tok.type == "MATMUL":
            decs: List[ast.Node] = []
            while self.match("MATMUL"):
                self.advance()
                decs.append(self.parse_expression())
                self.expect("NEWLINE", "Expected newline after decorator")
                self.skip_newlines()
            if self.match("KAAM"):
                fn = self.parse_func_def()
                fn.decorators = decs
                return fn
            if self.match("ASINC"):
                self.advance()
                fn = self.parse_func_def()
                return ast.AsyncFuncDef(line=fn.line, col=fn.col, name=fn.name, params=fn.params, body=fn.body, vararg=fn.vararg, kwarg=fn.kwarg, decorators=decs)
            raise ParserError("Decorator @ ke baad 'kaam' ya 'asinc kaam' aana chahiye", self.current())

        if tok.type == "KAAM":
            return self.parse_func_def()

        if tok.type == "KAKSHA":
            return self.parse_class_def()

        if tok.type == "EK_DO":
            self.advance()
            if self.match("NEWLINE", "DEDENT", "EOF"):
                return ast.YieldStmt(line=tok.line, col=tok.col, value=None)
            return ast.YieldStmt(line=tok.line, col=tok.col, value=self.parse_expression())

        if tok.type == "ASINC":
            self.advance()
            fn_node = self.parse_func_def()
            return ast.AsyncFuncDef(line=tok.line, col=tok.col, name=fn_node.name, params=fn_node.params, body=fn_node.body, vararg=fn_node.vararg, kwarg=fn_node.kwarg)

        if tok.type == "WAPAS":
            self.advance()
            if self.match("NEWLINE", "DEDENT", "EOF"):
                return ast.ReturnStmt(line=tok.line, col=tok.col, value=None)
            return ast.ReturnStmt(line=tok.line, col=tok.col, value=self.parse_expression())

        if tok.type == "CHHODO":
            self.advance()
            return ast.PassStmt(line=tok.line, col=tok.col)

        if tok.type == "MAANGO":
            self.advance()
            cond = self.parse_expression()
            msg = None
            if self.match("COMMA"):
                self.advance()
                msg = self.parse_expression()
            return ast.AssertStmt(line=tok.line, col=tok.col, condition=cond, message=msg)

        if tok.type == "MITAO":
            self.advance()
            target = self.parse_expression()
            return ast.DelStmt(line=tok.line, col=tok.col, target=target)

        if tok.type == "GLOBAL_NAAM":
            self.advance()
            names = [str(self.expect("IDENT", "Expected variable name after 'global_naam'").value)]
            while self.match("COMMA"):
                self.advance()
                names.append(str(self.expect("IDENT", "Expected variable name").value))
            return ast.GlobalStmt(line=tok.line, col=tok.col, names=names)

        if tok.type == "ROKO":
            self.advance()
            return ast.BreakStmt(line=tok.line, col=tok.col)

        if tok.type == "AAGE":
            self.advance()
            return ast.ContinueStmt(line=tok.line, col=tok.col)

        if tok.type == "LAAO":
            self.advance()
            mod_tok = self.expect("STRING", "Expected module name string after 'laao'")
            alias = None
            if self.match("JAISE"):
                self.advance()
                alias_tok = self.expect("IDENT", "Expected alias identifier after 'jaise'")
                alias = str(alias_tok.value)
            return ast.ImportStmt(line=tok.line, col=tok.col, module_name=str(mod_tok.value), alias=alias)

        expr = self.parse_expression()
        if self.match("ASSIGN", "PLUSEQ", "MINUSEQ", "MULEQ", "DIVEQ"):
            op_tok = self.advance()
            val = self.parse_expression()
            if not isinstance(expr, (ast.Identifier, ast.MemberExpr, ast.IndexExpr)):
                raise ParserError("Invalid assignment target", op_tok)
            return ast.AssignStmt(line=tok.line, col=tok.col, target=expr, op=str(op_tok.value), value=val)

        return ast.ExprStmt(line=tok.line, col=tok.col, expr=expr)

    def parse_if(self) -> ast.IfStmt:
        tok = self.expect("AGAR")
        cond = self.parse_expression()
        body = self.parse_block()
        cases: List[Tuple[ast.Node, List[ast.Node]]] = [(cond, body)]
        else_body = None

        self.skip_newlines()
        while True:
            if self.match("NAHI") and self.peek().type == "TO":
                self.advance()
                self.advance()
                c = self.parse_expression()
                b = self.parse_block()
                cases.append((c, b))
                self.skip_newlines()
            elif self.match("WARNA"):
                self.advance()
                if self.match("AGAR"):
                    self.advance()
                    c = self.parse_expression()
                    b = self.parse_block()
                    cases.append((c, b))
                    self.skip_newlines()
                else:
                    else_body = self.parse_block()
                    break
            else:
                break

        return ast.IfStmt(line=tok.line, col=tok.col, cases=cases, else_body=else_body)

    def parse_class_def(self) -> ast.ClassDef:
        tok = self.expect("KAKSHA")
        name_tok = self.expect("IDENT", "Expected class name after 'kaksha'")
        parent_name = None
        if self.match("LPAREN"):
            self.advance()
            if not self.match("RPAREN"):
                parent_tok = self.expect("IDENT", "Expected parent class name")
                parent_name = str(parent_tok.value)
            self.expect("RPAREN", "Expected ')' after parent class name")
        self.expect("COLON", "Expected ':' after class name")
        self.expect("NEWLINE", "Expected newline after ':'")
        self.skip_newlines()
        self.expect("INDENT", "Expected indented class body")
        methods: List[ast.FuncDef] = []
        while not self.match("DEDENT", "EOF"):
            self.skip_newlines()
            if self.match("DEDENT", "EOF"):
                break
            if not self.match("KAAM"):
                raise ParserError("Only 'kaam' methods are allowed inside 'kaksha' class", self.current())
            methods.append(self.parse_func_def())
            self.skip_newlines()
        self.expect("DEDENT", "Expected dedent at end of class")
        return ast.ClassDef(line=tok.line, col=tok.col, name=str(name_tok.value), parent=parent_name, methods=methods)

    def parse_func_def(self) -> ast.FuncDef:
        tok = self.expect("KAAM")
        name_tok = self.expect("IDENT", "Expected function name after 'kaam'")
        self.expect("LPAREN", "Expected '(' after function name")
        params: List[Tuple[str, Optional[ast.Node]]] = []
        vararg: Optional[str] = None
        kwarg: Optional[str] = None
        if not self.match("RPAREN"):
            while True:
                if self.match("POW"):
                    self.advance()
                    kw_tok = self.expect("IDENT", "Expected **kwargs name")
                    kwarg = str(kw_tok.value)
                elif self.match("MUL"):
                    self.advance()
                    va_tok = self.expect("IDENT", "Expected *args name")
                    vararg = str(va_tok.value)
                else:
                    p_tok = self.expect("IDENT", "Expected parameter name")
                    default_val = None
                    if self.match("ASSIGN"):
                        self.advance()
                        default_val = self.parse_expression()
                    pname = str(p_tok.value)
                    if any(existing == pname for existing, _ in params):
                        raise ParserError(f"Duplicate parameter name '{pname}'", p_tok)
                    params.append((pname, default_val))
                if not self.match("COMMA"):
                    break
                self.advance()
        self.expect("RPAREN", "Expected ')' after parameters")
        body = self.parse_block()
        return ast.FuncDef(line=tok.line, col=tok.col, name=str(name_tok.value), params=params, body=body, vararg=vararg, kwarg=kwarg)

    def parse_expression(self) -> ast.Node:
        node = self.parse_or()
        if self.match("AGAR"):
            tok = self.advance()
            cond = self.parse_or()
            self.expect("WARNA", "Expected 'warna' in ternary expression")
            false_expr = self.parse_expression()
            return ast.TernaryExpr(line=tok.line, col=tok.col, true_expr=node, condition=cond, false_expr=false_expr)
        return node

    def parse_or(self) -> ast.Node:
        node = self.parse_and()
        while self.match("OR"):
            op_tok = self.advance()
            right = self.parse_and()
            node = ast.BinaryOp(line=op_tok.line, col=op_tok.col, left=node, op="or", right=right)
        return node

    def parse_and(self) -> ast.Node:
        node = self.parse_not()
        while self.match("AND"):
            op_tok = self.advance()
            right = self.parse_not()
            node = ast.BinaryOp(line=op_tok.line, col=op_tok.col, left=node, op="and", right=right)
        return node

    def parse_not(self) -> ast.Node:
        if self.match("NAHI"):
            op_tok = self.advance()
            return ast.UnaryOp(line=op_tok.line, col=op_tok.col, op="not", operand=self.parse_not())
        return self.parse_comparison()

    def _match_cmp_op(self) -> bool:
        if self.match("EQ", "NEQ", "LT", "LTE", "GT", "GTE", "MEIN"):
            return True
        if self.match("NAHI") and self.peek().type == "MEIN":
            return True
        return False

    def parse_comparison(self) -> ast.Node:
        first = self.parse_add()
        if not self._match_cmp_op():
            return first
        operands = [first]
        ops = []
        while self._match_cmp_op():
            if self.match("NAHI") and self.peek().type == "MEIN":
                self.advance()
                self.advance()
                ops.append("not in")
            elif self.match("MEIN"):
                self.advance()
                ops.append("in")
            else:
                op_tok = self.advance()
                ops.append(str(op_tok.value))
            operands.append(self.parse_add())
        if len(ops) == 1:
            return ast.BinaryOp(line=first.line, col=first.col, left=operands[0], op=ops[0], right=operands[1])
        return ast.ChainedComparison(line=first.line, col=first.col, operands=operands, ops=ops)

    def parse_add(self) -> ast.Node:
        node = self.parse_mul()
        while self.match("PLUS", "MINUS"):
            op_tok = self.advance()
            right = self.parse_mul()
            node = ast.BinaryOp(line=op_tok.line, col=op_tok.col, left=node, op=str(op_tok.value), right=right)
        return node

    def parse_mul(self) -> ast.Node:
        node = self.parse_unary()
        while self.match("MUL", "DIV", "MOD", "MATMUL"):
            op_tok = self.advance()
            right = self.parse_unary()
            node = ast.BinaryOp(line=op_tok.line, col=op_tok.col, left=node, op=str(op_tok.value), right=right)
        return node

    def parse_power(self) -> ast.Node:
        node = self.parse_postfix()
        if self.match("POW"):
            op_tok = self.advance()
            right = self.parse_unary()
            return ast.BinaryOp(line=op_tok.line, col=op_tok.col, left=node, op="**", right=right)
        return node

    def parse_unary(self) -> ast.Node:
        if self.match("INTEZAR"):
            op_tok = self.advance()
            return ast.AwaitExpr(line=op_tok.line, col=op_tok.col, expr=self.parse_unary())
        if self.match("MINUS", "PLUS"):
            op_tok = self.advance()
            return ast.UnaryOp(line=op_tok.line, col=op_tok.col, op=str(op_tok.value), operand=self.parse_unary())
        return self.parse_power()

    def parse_postfix(self) -> ast.Node:
        node = self.parse_primary()
        while True:
            if self.match("LPAREN"):
                tok = self.advance()
                args: List[ast.Node] = []
                kwargs: List[Tuple[str, ast.Node]] = []
                if not self.match("RPAREN"):
                    while not self.match("RPAREN"):
                        if self.match("IDENT") and self.peek().type == "ASSIGN":
                            k_tok = self.advance()
                            self.advance()
                            v_expr = self.parse_expression()
                            kwargs.append((str(k_tok.value), v_expr))
                        elif self.match("POW"):
                            st_tok = self.advance()
                            args.append(ast.KwStarArg(line=st_tok.line, col=st_tok.col, expr=self.parse_expression()))
                        elif self.match("MUL"):
                            st_tok = self.advance()
                            args.append(ast.StarArg(line=st_tok.line, col=st_tok.col, expr=self.parse_expression()))
                        else:
                            if kwargs:
                                raise ParserError("Positional argument cannot follow keyword argument", self.current())
                            args.append(self.parse_expression())
                        if not self.match("COMMA"):
                            break
                        self.advance()
                self.expect("RPAREN", "Expected ')' after arguments")
                node = ast.CallExpr(line=tok.line, col=tok.col, callee=node, args=args, kwargs=kwargs)
            elif self.match("DOT"):
                tok = self.advance()
                m_tok = self.expect("IDENT", "Expected property or method name after '.'")
                node = ast.MemberExpr(line=tok.line, col=tok.col, obj=node, member=str(m_tok.value))
            elif self.match("LBRACKET"):
                tok = self.advance()
                if self.match("COLON"):
                    self.advance()
                    stop = None if self.match("RBRACKET", "COLON") else self.parse_expression()
                    step = None
                    if self.match("COLON"):
                        self.advance()
                        step = None if self.match("RBRACKET") else self.parse_expression()
                    self.expect("RBRACKET", "Expected ']' after slice")
                    node = ast.SliceExpr(line=tok.line, col=tok.col, obj=node, start=None, stop=stop, step=step)
                else:
                    idx_expr = self.parse_expression()
                    if self.match("COLON"):
                        self.advance()
                        stop = None if self.match("RBRACKET", "COLON") else self.parse_expression()
                        step = None
                        if self.match("COLON"):
                            self.advance()
                            step = None if self.match("RBRACKET") else self.parse_expression()
                        self.expect("RBRACKET", "Expected ']' after slice")
                        node = ast.SliceExpr(line=tok.line, col=tok.col, obj=node, start=idx_expr, stop=stop, step=step)
                    else:
                        self.expect("RBRACKET", "Expected ']' after index")
                        node = ast.IndexExpr(line=tok.line, col=tok.col, obj=node, index=idx_expr)
            else:
                break
        return node

    def parse_primary(self) -> ast.Node:
        tok = self.current()
        if tok.type == "NUMBER":
            self.advance()
            return ast.NumberLit(line=tok.line, col=tok.col, value=tok.value)
        if tok.type == "STRING":
            self.advance()
            return ast.StringLit(line=tok.line, col=tok.col, value=str(tok.value))
        if tok.type == "FSTRING":
            self.advance()
            return ast.FStringLit(line=tok.line, col=tok.col, template=str(tok.value))
        if tok.type == "CHHOTA_KAAM":
            self.advance()
            self.expect("LPAREN", "Expected '(' after 'chhota_kaam'")
            lparams: List[str] = []
            if not self.match("RPAREN"):
                while True:
                    lp_tok = self.expect("IDENT", "Expected parameter name")
                    lp_name = str(lp_tok.value)
                    if lp_name in lparams:
                        raise ParserError(f"Duplicate parameter name '{lp_name}'", lp_tok)
                    lparams.append(lp_name)
                    if not self.match("COMMA"):
                        break
                    self.advance()
            self.expect("RPAREN", "Expected ')'")
            self.expect("COLON", "Expected ':' after lambda parameters")
            body_expr = self.parse_expression()
            return ast.LambdaExpr(line=tok.line, col=tok.col, params=lparams, body=body_expr)
        if tok.type == "BOOL":
            self.advance()
            return ast.BoolLit(line=tok.line, col=tok.col, value=bool(tok.value))
        if tok.type == "KHALI":
            self.advance()
            return ast.NoneLit(line=tok.line, col=tok.col)
        if tok.type == "IDENT":
            self.advance()
            return ast.Identifier(line=tok.line, col=tok.col, name=str(tok.value))
        if tok.type == "LPAREN":
            self.advance()
            if self.match("RPAREN"):
                self.advance()
                return ast.ListLit(line=tok.line, col=tok.col, elements=[])
            expr = self.parse_expression()
            if self.match("COMMA"):
                elems = [expr]
                self.advance()
                while not self.match("RPAREN"):
                    elems.append(self.parse_expression())
                    if not self.match("COMMA"):
                        break
                    self.advance()
                self.expect("RPAREN", "Expected ')'")
                return ast.ListLit(line=tok.line, col=tok.col, elements=elems)
            self.expect("RPAREN", "Expected ')'")
            return expr
        if tok.type == "LBRACKET":
            self.advance()
            if self.match("RBRACKET"):
                self.advance()
                return ast.ListLit(line=tok.line, col=tok.col, elements=[])
            first_expr = self.parse_expression()
            if self.match("HAR"):
                self.advance()
                v_tok = self.expect("IDENT", "Expected variable name in list comprehension")
                self.expect("MEIN", "Expected 'mein' in list comprehension")
                it_expr = self.parse_or()
                cond_expr = None
                if self.match("AGAR"):
                    self.advance()
                    cond_expr = self.parse_expression()
                self.expect("RBRACKET", "Expected ']' after list comprehension")
                return ast.ListComp(line=tok.line, col=tok.col, expr=first_expr, var_name=str(v_tok.value), iterable=it_expr, condition=cond_expr)
            elements: List[ast.Node] = [first_expr]
            if self.match("COMMA"):
                self.advance()
                while not self.match("RBRACKET"):
                    elements.append(self.parse_expression())
                    if not self.match("COMMA"):
                        break
                    self.advance()
            self.expect("RBRACKET", "Expected ']'")
            return ast.ListLit(line=tok.line, col=tok.col, elements=elements)
        if tok.type == "LBRACE":
            self.advance()
            if self.match("RBRACE"):
                self.advance()
                return ast.DictLit(line=tok.line, col=tok.col, pairs=[])
            first_k = self.parse_expression()
            if self.match("COLON"):
                self.advance()
                first_v = self.parse_expression()
                if self.match("HAR"):
                    self.advance()
                    dv_tok = self.expect("IDENT", "Expected variable name in dict comprehension")
                    self.expect("MEIN", "Expected 'mein' in dict comprehension")
                    dit_expr = self.parse_or()
                    dcond_expr = None
                    if self.match("AGAR"):
                        self.advance()
                        dcond_expr = self.parse_expression()
                    self.expect("RBRACE", "Expected '}' after dict comprehension")
                    return ast.DictComp(line=tok.line, col=tok.col, key_expr=first_k, val_expr=first_v, var_name=str(dv_tok.value), iterable=dit_expr, condition=dcond_expr)
                pairs: List[Tuple[ast.Node, ast.Node]] = [(first_k, first_v)]
                if self.match("COMMA"):
                    self.advance()
                    while not self.match("RBRACE"):
                        key = self.parse_expression()
                        self.expect("COLON", "Expected ':' in dictionary literal")
                        val = self.parse_expression()
                        pairs.append((key, val))
                        if not self.match("COMMA"):
                            break
                        self.advance()
                self.expect("RBRACE", "Expected '}'")
                return ast.DictLit(line=tok.line, col=tok.col, pairs=pairs)
            set_elems = [first_k]
            if self.match("COMMA"):
                self.advance()
                while not self.match("RBRACE"):
                    set_elems.append(self.parse_expression())
                    if not self.match("COMMA"):
                        break
                    self.advance()
            self.expect("RBRACE", "Expected '}'")
            return ast.CallExpr(line=tok.line, col=tok.col, callee=ast.Identifier(line=tok.line, col=tok.col, name="samuh"), args=[ast.ListLit(line=tok.line, col=tok.col, elements=set_elems)], kwargs=[])

        raise ParserError("Unexpected token in expression", tok)
