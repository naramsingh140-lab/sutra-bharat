"""Native Hinglish Database Library ('khata') for Sutra v6.0 backed by SQLite."""

import os
import re
import sqlite3
from typing import Any, Dict, List, Optional


SQL_RESERVED = {'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'DROP', 'TABLE', 'FROM', 'WHERE', 'CREATE', 'ALTER', 'INTO', 'VALUES'}

def _safe_ident(name: str) -> str:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(name)) or str(name).upper() in SQL_RESERVED:
        raise ValueError(f"Invalid table/column name: '{name}'")
    return name


class KhataDB:
    """Safe, easy Hinglish SQLite wrapper."""

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def table_banao(self, table: str, columns: Dict[str, str]) -> str:
        t = _safe_ident(table)
        if not columns:
            raise ValueError("Kam se kam 1 column dena zaroori hai.")
        type_map = {"text": "TEXT", "shabd": "TEXT", "int": "INTEGER", "ank": "INTEGER", "float": "REAL", "number": "REAL"}
        cols_sql = ["id INTEGER PRIMARY KEY AUTOINCREMENT"]
        for cname, ctype in columns.items():
            cn = _safe_ident(cname)
            if cn.lower() == 'id':
                raise ValueError("'id' column auto-create hota hai, doosra naam dein.")
            sql_t = type_map.get(str(ctype).lower(), "TEXT")
            cols_sql.append(f"{cn} {sql_t}")
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS {t} ({', '.join(cols_sql)})")
        self._conn.commit()
        return t

    def jodo(self, table: str, row: Dict[str, Any]) -> int:
        t = _safe_ident(table)
        if not isinstance(row, dict) or not row:
            raise ValueError("jodo() ko ek non-empty dictionary chahiye.")
        cols = [_safe_ident(k) for k in row.keys()]
        placeholders = ", ".join(["?"] * len(cols))
        cur = self._conn.execute(
            f"INSERT INTO {t} ({', '.join(cols)}) VALUES ({placeholders})",
            list(row.values()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def nikalo(self, table: str, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        t = _safe_ident(table)
        sql = f"SELECT * FROM {t}"
        params: List[Any] = []
        if where:
            clauses = []
            for k, v in where.items():
                clauses.append(f"{_safe_ident(k)} = ?")
                params.append(v)
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def badlo(self, table: str, updates: Dict[str, Any], where: Dict[str, Any]) -> int:
        t = _safe_ident(table)
        if not updates or not where:
            raise ValueError("badlo() ke liye updates aur where dono chahiye.")
        set_parts = [f"{_safe_ident(k)} = ?" for k in updates.keys()]
        w_parts = [f"{_safe_ident(k)} = ?" for k in where.keys()]
        params = list(updates.values()) + list(where.values())
        cur = self._conn.execute(f"UPDATE {t} SET {', '.join(set_parts)} WHERE {' AND '.join(w_parts)}", params)
        self._conn.commit()
        return int(cur.rowcount)

    def hatao(self, table: str, where: Dict[str, Any]) -> int:
        t = _safe_ident(table)
        if not where:
            raise ValueError("hatao() ke liye where condition zaroori hai (poori table bachane ke liye).")
        w_parts = [f"{_safe_ident(k)} = ?" for k in where.keys()]
        cur = self._conn.execute(f"DELETE FROM {t} WHERE {' AND '.join(w_parts)}", list(where.values()))
        self._conn.commit()
        return int(cur.rowcount)

    def band_karo(self) -> None:
        self._conn.close()


def khata_kholo(path: str) -> KhataDB:
    return KhataDB(path)
