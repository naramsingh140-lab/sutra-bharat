"""AST Node definitions for Sutra."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Node:
    line: int = 0
    col: int = 0


@dataclass
class Program(Node):
    statements: List[Node] = field(default_factory=list)


@dataclass
class NumberLit(Node):
    value: float = 0


@dataclass
class StringLit(Node):
    value: str = ""


@dataclass
class BoolLit(Node):
    value: bool = False


@dataclass
class NoneLit(Node):
    pass


@dataclass
class ListLit(Node):
    elements: List[Node] = field(default_factory=list)


@dataclass
class DictLit(Node):
    pairs: List[Tuple[Node, Node]] = field(default_factory=list)


@dataclass
class Identifier(Node):
    name: str = ""


@dataclass
class BinaryOp(Node):
    left: Node = field(default_factory=Node)
    op: str = ""
    right: Node = field(default_factory=Node)


@dataclass
class UnaryOp(Node):
    op: str = ""
    operand: Node = field(default_factory=Node)


@dataclass
class CallExpr(Node):
    callee: Node = field(default_factory=Node)
    args: List[Node] = field(default_factory=list)
    kwargs: List[Tuple[str, Node]] = field(default_factory=list)


@dataclass
class MemberExpr(Node):
    obj: Node = field(default_factory=Node)
    member: str = ""


@dataclass
class IndexExpr(Node):
    obj: Node = field(default_factory=Node)
    index: Node = field(default_factory=Node)


@dataclass
class VarDecl(Node):
    name: str = ""
    value: Node = field(default_factory=Node)


@dataclass
class AssignStmt(Node):
    target: Node = field(default_factory=Node)
    op: str = "="
    value: Node = field(default_factory=Node)


@dataclass
class PrintStmt(Node):
    expressions: List[Node] = field(default_factory=list)


@dataclass
class IfStmt(Node):
    cases: List[Tuple[Node, List[Node]]] = field(default_factory=list)
    else_body: Optional[List[Node]] = None


@dataclass
class WhileStmt(Node):
    condition: Node = field(default_factory=Node)
    body: List[Node] = field(default_factory=list)


@dataclass
class ForEachStmt(Node):
    var_name: str = ""
    iterable: Node = field(default_factory=Node)
    body: List[Node] = field(default_factory=list)
    var_names: Optional[List[str]] = None


@dataclass
class FuncDef(Node):
    name: str = ""
    params: List[Tuple[str, Optional[Node]]] = field(default_factory=list)
    body: List[Node] = field(default_factory=list)
    vararg: Optional[str] = None
    kwarg: Optional[str] = None
    decorators: List[Node] = field(default_factory=list)


@dataclass
class ReturnStmt(Node):
    value: Optional[Node] = None


@dataclass
class BreakStmt(Node):
    pass


@dataclass
class ContinueStmt(Node):
    pass


@dataclass
class ImportStmt(Node):
    module_name: str = ""
    alias: Optional[str] = None


@dataclass
class ExprStmt(Node):
    expr: Node = field(default_factory=Node)


@dataclass
class TryCatchStmt(Node):
    try_body: List[Node] = field(default_factory=list)
    err_name: Optional[str] = None
    catch_body: List[Node] = field(default_factory=list)
    finally_body: Optional[List[Node]] = None


@dataclass
class SliceExpr(Node):
    obj: Node = field(default_factory=Node)
    start: Optional[Node] = None
    stop: Optional[Node] = None
    step: Optional[Node] = None


@dataclass
class ChainedComparison(Node):
    operands: List[Node] = field(default_factory=list)
    ops: List[str] = field(default_factory=list)


@dataclass
class ClassDef(Node):
    name: str = ""
    parent: Optional[str] = None
    methods: List[FuncDef] = field(default_factory=list)


@dataclass
class ListComp(Node):
    expr: Node = field(default_factory=Node)
    var_name: str = ""
    iterable: Node = field(default_factory=Node)
    condition: Optional[Node] = None


@dataclass
class LambdaExpr(Node):
    params: List[str] = field(default_factory=list)
    body: Node = field(default_factory=Node)


@dataclass
class FStringLit(Node):
    template: str = ""


@dataclass
class YieldStmt(Node):
    value: Optional[Node] = None


@dataclass
class AsyncFuncDef(Node):
    name: str = ""
    params: List[Tuple[str, Optional[Node]]] = field(default_factory=list)
    body: List[Node] = field(default_factory=list)
    vararg: Optional[str] = None
    kwarg: Optional[str] = None
    decorators: List[Node] = field(default_factory=list)


@dataclass
class AwaitExpr(Node):
    expr: Node = field(default_factory=Node)


@dataclass
class DictComp(Node):
    key_expr: Node = field(default_factory=Node)
    val_expr: Node = field(default_factory=Node)
    var_name: str = ""
    iterable: Node = field(default_factory=Node)
    condition: Optional[Node] = None


@dataclass
class RaiseStmt(Node):
    value: Optional[Node] = None


@dataclass
class WithStmt(Node):
    expr: Node = field(default_factory=Node)
    var_name: Optional[str] = None
    body: List[Node] = field(default_factory=list)


@dataclass
class UnpackVarDecl(Node):
    names: List[str] = field(default_factory=list)
    value: Node = field(default_factory=Node)


@dataclass
class PassStmt(Node):
    pass


@dataclass
class AssertStmt(Node):
    condition: Node = field(default_factory=Node)
    message: Optional[Node] = None


@dataclass
class DelStmt(Node):
    target: Node = field(default_factory=Node)


@dataclass
class GlobalStmt(Node):
    names: List[str] = field(default_factory=list)


@dataclass
class TernaryExpr(Node):
    true_expr: Node = field(default_factory=Node)
    condition: Node = field(default_factory=Node)
    false_expr: Node = field(default_factory=Node)


@dataclass
class StarArg(Node):
    expr: Node = field(default_factory=Node)


@dataclass
class KwStarArg(Node):
    expr: Node = field(default_factory=Node)
