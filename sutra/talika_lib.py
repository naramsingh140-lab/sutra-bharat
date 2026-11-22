"""Native Hinglish Data Table Library ('talika', Pandas-style) for Sutra v6.0."""

import csv
import os
from typing import Any, Callable, Dict, List, Optional, Union


class Talika:
    """Easy Hinglish DataFrame / Table with filtering, grouping, sorting, and aggregations."""

    def __init__(self, rows: List[Dict[str, Any]], headers: Optional[List[str]] = None):
        self.rows: List[Dict[str, Any]] = [dict(r) for r in rows]
        if headers is not None:
            self.headers = list(headers)
        elif self.rows:
            self.headers = list(self.rows[0].keys())
        else:
            self.headers = []

    def ginti(self) -> int:
        return len(self.rows)

    def columns(self) -> List[str]:
        return list(self.headers)

    def chuno(self, cols: List[str]) -> "Talika":
        for c in cols:
            if self.headers and c not in self.headers:
                raise ValueError(f"Column '{c}' talika mein nahi mila.")
        new_rows = [{c: r.get(c) for c in cols} for r in self.rows]
        return Talika(new_rows, headers=cols)

    def chhanto(self, col: str, op: str, val: Any) -> "Talika":
        ops: Dict[str, Callable[[Any, Any], bool]] = {
            "==": lambda a, b: a == b,
            "!=": lambda a, b: a != b,
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            "contains": lambda a, b: str(b).lower() in str(a).lower(),
        }
        if op not in ops:
            raise ValueError(f"Unsupported filter operator '{op}'. Use ==, !=, >, >=, <, <=, contains")
        fn = ops[op]
        filtered = [r for r in self.rows if col in r and r[col] is not None and fn(r[col], val)]
        return Talika(filtered, headers=self.headers)

    def sajao(self, col: str, ulta: bool = False) -> "Talika":
        if self.headers and col not in self.headers:
            raise ValueError(f"Column '{col}' talika mein nahi mila.")
        sorted_rows = sorted(self.rows, key=lambda r: (r.get(col) is None, r.get(col)), reverse=bool(ulta))
        return Talika(sorted_rows, headers=self.headers)

    def _num_col(self, col: str) -> List[float]:
        if not self.rows:
            raise ValueError("Talika khali hai.")
        if self.headers and col not in self.headers:
            raise ValueError(f"Column '{col}' talika mein nahi mila.")
        vals = []
        for r in self.rows:
            try:
                vals.append(float(r[col]))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Column '{col}' mein non-numeric value hai: {r.get(col)!r}") from exc
        return vals

    def jod(self, col: str) -> float:
        return float(sum(self._num_col(col)))

    def ausat(self, col: str) -> float:
        vals = self._num_col(col)
        return float(sum(vals) / len(vals))

    def sabse_bada(self, col: str) -> float:
        return float(max(self._num_col(col)))

    def sabse_chhota(self, col: str) -> float:
        return float(min(self._num_col(col)))

    def group_karo(self, by_col: str, target_col: str, kaam_type: str = "jod") -> "Talika":
        groups: Dict[Any, List[float]] = {}
        for idx, r in enumerate(self.rows, 1):
            k = r.get(by_col)
            try:
                val = float(r[target_col])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"group_karo() row {idx} mein '{target_col}' non-numeric/missing hai: {r.get(target_col)!r}") from exc
            groups.setdefault(k, []).append(val)
        out_rows = []
        for k, vals in groups.items():
            if kaam_type == "jod":
                agg = sum(vals)
            elif kaam_type == "ausat":
                agg = sum(vals) / len(vals)
            elif kaam_type == "ginti":
                agg = len(vals)
            else:
                raise ValueError("kaam_type 'jod', 'ausat', ya 'ginti' hona chahiye.")
            out_rows.append({by_col: k, f"{target_col}_{kaam_type}": round(agg, 4)})
        return Talika(out_rows, headers=[by_col, f"{target_col}_{kaam_type}"])

    def bachao(self, path: str) -> str:
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.headers)
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def to_list(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.rows]

    def __repr__(self) -> str:
        return f"Talika(rows={len(self.rows)}, cols={self.headers})"


def talika_lo(path: str) -> Talika:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = []
        for raw in reader:
            parsed: Dict[str, Any] = {}
            for k, v in raw.items():
                try:
                    parsed[k] = int(v) if v.isdigit() else float(v)
                except (ValueError, AttributeError):
                    parsed[k] = v
            rows.append(parsed)
    return Talika(rows, headers=headers)


def talika_banao(rows: List[Dict[str, Any]]) -> Talika:
    return Talika(rows)
