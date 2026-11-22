"""Modern Python-Grade Libraries for Sutra v9.0:
- gyan (Document RAG & Vector Search)
- kagaz (Excel .xlsx & PDF)
- jaal_web (HTML Scraping / BeautifulSoup)
- suraksha (Security, Salted Password Hashing, Tokens)
- SutraWebApp (FastAPI-style GET/POST Router)
"""

import hashlib
import hmac
import http.server
import json
import os
import re
import secrets
import threading
from typing import Any, Callable, Dict, List, Optional
import numpy as np

import openpyxl
import pypdf
from bs4 import BeautifulSoup


# ---------------- 1. GYAN (DOCUMENT RAG & VECTOR SEARCH) ----------------

class GyanStore:
    """In-memory TF-IDF Cosine-Similarity Vector Store for Document RAG."""

    def __init__(self, chunk_size: int = 300):
        if int(chunk_size) <= 0:
            raise ValueError('chunk_size must be > 0')
        self.chunk_size = int(chunk_size)
        self.chunks: List[Dict[str, Any]] = []

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", str(text).lower())

    def jodo_text(self, text: str, source: str = "text") -> int:
        words = str(text).split()
        added = 0
        for i in range(0, len(words), self.chunk_size):
            chunk = " ".join(words[i : i + self.chunk_size]).strip()
            if chunk:
                self.chunks.append({"text": chunk, "source": source, "tokens": self._tokenize(chunk)})
                added += 1
        return added

    def jodo_pdf(self, path: str) -> int:
        pages = pdf_padho(path)
        total = 0
        for idx, ptext in enumerate(pages, 1):
            total += self.jodo_text(ptext, source=f"{os.path.basename(path)}#page{idx}")
        return total

    def khojo(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if int(top_k) <= 0 or not self.chunks:
            return []
        q_toks = self._tokenize(query)
        if not q_toks:
            return []
        vocab: Dict[str, int] = {}
        for ch in self.chunks:
            for t in ch["tokens"]:
                if t not in vocab:
                    vocab[t] = len(vocab)
        for t in q_toks:
            if t not in vocab:
                vocab[t] = len(vocab)
        V = len(vocab)
        N = len(self.chunks)

        # Document frequency for IDF
        df = np.zeros(V, dtype=np.float64)
        for ch in self.chunks:
            for t in set(ch["tokens"]):
                df[vocab[t]] += 1.0
        idf = np.log((N + 1.0) / (df + 1.0)) + 1.0

        def vec(toks: List[str]) -> np.ndarray:
            v = np.zeros(V, dtype=np.float64)
            for t in toks:
                v[vocab[t]] += 1.0
            v = v * idf
            norm = np.linalg.norm(v)
            return v / norm if norm > 0 else v

        q_vec = vec(q_toks)
        scored = []
        for ch in self.chunks:
            c_vec = vec(ch["tokens"])
            score = float(np.dot(q_vec, c_vec))
            scored.append({"text": ch["text"], "source": ch["source"], "score": round(score, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: int(top_k)]

    def pucho(self, query: str, llm_client: Any = None, top_k: int = 3) -> Dict[str, Any]:
        hits = self.khojo(query, top_k=top_k)
        context = "\n---\n".join(h["text"] for h in hits)
        if llm_client is not None:
            ans = llm_client.ask(f"Context:\n{context}\n\nQuestion: {query}", system="Answer using the provided context.")
        else:
            ans = hits[0]["text"] if hits else "Koi relevant jankari nahi mili."
        return {"answer": ans, "sources": hits}


def gyan_banao(chunk_size: int = 300) -> GyanStore:
    return GyanStore(chunk_size=chunk_size)


# ---------------- 2. KAGAZ (EXCEL .XLSX & PDF) ----------------

def excel_likho(path: str, rows: List[Any], sheet: str = "Sheet1") -> str:
    if not rows:
        raise ValueError("excel_likho ko non-empty rows chahiye.")
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = str(sheet)
    if not isinstance(rows[0], (dict, list, tuple)):
        raise ValueError('excel_likho rows must be dicts or lists/tuples')
    if isinstance(rows[0], dict):
        headers = list(rows[0].keys())
        ws.append(headers)
        for r in rows:
            ws.append([r.get(h) for h in headers])
    else:
        for r in rows:
            ws.append(list(r))
    wb.save(path)
    return path


def excel_padho(path: str, sheet: Optional[str] = None) -> List[Dict[str, Any]]:
    wb = openpyxl.load_workbook(path, data_only=True)
    if sheet and sheet not in wb.sheetnames:
        raise ValueError(f"Worksheet '{sheet}' nahi mili. Available: {wb.sheetnames}")
    ws = wb[sheet] if sheet else wb.active
    all_rows = list(ws.iter_rows(values_only=True))
    if not all_rows:
        return []
    headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(all_rows[0])]
    out = []
    for r in all_rows[1:]:
        if all(c is None for c in r):
            continue
        out.append({headers[i]: r[i] for i in range(len(headers))})
    return out


def pdf_padho(path: str) -> List[str]:
    reader = pypdf.PdfReader(path)
    return [(page.extract_text() or "").strip() for page in reader.pages]


def pdf_jodo(pdf_paths: List[str], out_path: str) -> str:
    if not pdf_paths:
        raise ValueError("pdf_jodo ko kam se kam 1 PDF path chahiye.")
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    writer = pypdf.PdfWriter()
    for p in pdf_paths:
        writer.append(p)
    with open(out_path, "wb") as f:
        writer.write(f)
    return out_path


# ---------------- 3. JAAL_WEB (HTML SCRAPING / BEAUTIFULSOUP) ----------------

def html_se_nikalo(html: str, tag: str) -> List[Dict[str, Any]]:
    soup = BeautifulSoup(str(html), "html.parser")
    return [{"text": el.get_text(strip=True), "attrs": dict(el.attrs)} for el in soup.find_all(str(tag))]


def html_links(html: str) -> List[Dict[str, str]]:
    soup = BeautifulSoup(str(html), "html.parser")
    return [{"text": a.get_text(strip=True), "href": str(a.get("href", ""))} for a in soup.find_all("a", href=True)]


def html_text(html: str) -> str:
    soup = BeautifulSoup(str(html), "html.parser")
    return soup.get_text(separator=" ", strip=True)


# ---------------- 4. SURAKSHA (SECURITY, HASHING & TOKENS) ----------------

def hash_karo(text: str, algo: str = "sha256") -> str:
    a = str(algo).lower()
    if a not in ("sha256", "sha512", "md5", "sha1"):
        raise ValueError(f"Unsupported hash algorithm: {algo}")
    h = hashlib.new(a)
    h.update(str(text).encode("utf-8"))
    return h.hexdigest()


def password_banao(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), salt.encode("utf-8"), 100000)
    return f"{salt}${dk.hex()}"


def password_jaanch(password: str, hashed: str) -> bool:
    try:
        salt, expected = str(hashed).split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), salt.encode("utf-8"), 100000)
    return hmac.compare_digest(dk.hex(), expected)


def token_banao(length: int = 32) -> str:
    if int(length) <= 0:
        raise ValueError("length must be > 0")
    return secrets.token_urlsafe(int(length))


# ---------------- 5. UPGRADED WEB ROUTER (FASTAPI-STYLE) ----------------

class SutraWebApp:
    """FastAPI-style HTTP GET/POST Router for Sutra."""

    def __init__(self):
        self.routes: Dict[str, Dict[str, Callable[..., Any]]] = {"GET": {}, "POST": {}}
        self._server: Optional[http.server.HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    def get(self, path: str, fn: Callable[..., Any]) -> "SutraWebApp":
        self.routes["GET"][str(path)] = fn
        return self

    def post(self, path: str, fn: Callable[..., Any]) -> "SutraWebApp":
        self.routes["POST"][str(path)] = fn
        return self

    def start(self, port: int = 0, background: bool = True) -> int:
        app_ref = self

        class RouterHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, code: int, payload: Any) -> None:
                data = json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                clean_path = self.path.split("?", 1)[0]
                fn = app_ref.routes["GET"].get(clean_path)
                if fn is None:
                    self._send_json(404, {"error": f"Route GET {clean_path} not found"})
                    return
                try:
                    self._send_json(200, fn())
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

            def do_POST(self):
                clean_path = self.path.split("?", 1)[0]
                fn = app_ref.routes["POST"].get(clean_path)
                if fn is None:
                    self._send_json(404, {"error": f"Route POST {clean_path} not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    body = json.loads(raw)
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                try:
                    self._send_json(200, fn(body))
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

        self._server = http.server.HTTPServer(("127.0.0.1", int(port)), RouterHandler)
        self.port = self._server.server_address[1]
        if background:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        else:
            self._server.serve_forever()
        return self.port

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def web_app_banao() -> SutraWebApp:
    return SutraWebApp()
