"""Mandatory Standard Libraries for Sutra v3: file, samay, chart, shabd (NLP), awaz (Audio), web."""

import http.server
import json
import os
import re
import threading
import time
import urllib.request
import urllib.error
import wave
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .ai_engine import Tensor, andaaza


# ---------------- 1. FILE & JSON LIBRARY ----------------

def folder_files(path: str = ".") -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Folder '{path}' nahi mila.")
    return sorted(os.listdir(path))


def file_hai(path: str) -> bool:
    return os.path.exists(path)


def file_padho(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def file_likho(path: str, text: Any) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(text))
    return path


def json_padho(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def json_likho(path: str, data: Any) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        def _default(o):
            if isinstance(o, Tensor): return o.to_list()
            if isinstance(o, np.ndarray): return o.tolist()
            raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")
        json.dump(data, f, indent=2, ensure_ascii=False, default=_default)
    return path


# ---------------- 2. SAMAY (TIME & DATE) LIBRARY ----------------

def abhi() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def tareekh() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def ghadi() -> str:
    return datetime.now().strftime("%H:%M:%S")


def ruko_second(seconds: float) -> None:
    time.sleep(float(seconds))


def timer_shuru() -> float:
    return time.perf_counter()


def timer_band(start_time: float) -> float:
    return round(time.perf_counter() - float(start_time), 4)


# ---------------- 3. CHART / VISUALIZATION LIBRARY ----------------

def loss_graph(history: List[float], out_path: str = "loss.png", title: str = "Sutra Training Loss") -> str:
    if isinstance(history, dict) and "history" in history:
        history = history["history"]
    if not history:
        raise ValueError("Graph banane ke liye kam se kam 1 loss value chahiye.")
    plt.figure(figsize=(7, 4))
    try:
        plt.plot(range(1, len(history) + 1), history, color="#2563eb", linewidth=2)
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
    finally:
        plt.close()
    return out_path


def bar_chart(labels: List[str], values: List[float], out_path: str = "bar.png", title: str = "Sutra Bar Chart") -> str:
    if len(labels) == 0 or len(labels) != len(values):
        raise ValueError('labels and values must be non-empty and equal length')
    plt.figure(figsize=(7, 4))
    try:
        plt.bar([str(l) for l in labels], values, color="#10b981")
        plt.title(title)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
    finally:
        plt.close()
    return out_path


def line_chart(x: List[float], y: List[float], out_path: str = "line.png", title: str = "Sutra Line Chart") -> str:
    if len(x) == 0 or len(x) != len(y):
        raise ValueError('x and y must be non-empty and equal length')
    plt.figure(figsize=(7, 4))
    try:
        plt.plot(x, y, marker="o", color="#f59e0b")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
    finally:
        plt.close()
    return out_path


# ---------------- 4. SHABD (NLP & TEXT AI) LIBRARY ----------------

def shabd_saaf(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def tukde_karo(text: str) -> List[str]:
    s = shabd_saaf(text)
    return s.split() if s else []


def vocab_banao(texts: List[str]) -> Dict[str, int]:
    vocab: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for t in texts:
        for tok in tukde_karo(t):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def text_se_tensor(texts: List[str], vocab: Dict[str, int]) -> Tensor:
    """Bag-of-words / frequency Tensor (N, vocab_size) ready for Sutra neural nets."""
    vsize = len(vocab)
    mat = np.zeros((len(texts), vsize), dtype=np.float64)
    for i, t in enumerate(texts):
        for tok in tukde_karo(t):
            idx = vocab.get(tok, 1)
            mat[i, idx] += 1.0
    return Tensor(mat, requires_grad=False)


def sentiment(text: str) -> Dict[str, Any]:
    """Rule-based Hindi/Hinglish/English sentiment classifier with negation handling."""
    toks = tukde_karo(text)
    pos = {"accha", "acchi", "acche", "badhiya", "uttam", "shabaash", "shandar", "khush", "mast", "good", "great", "best", "love", "awesome", "sahi", "fast"}
    neg = {"bura", "buri", "kharab", "bekar", "bekaar", "ghatiya", "dukh", "ganda", "gandi", "bad", "worst", "hate", "galat", "mushkil", "slow"}
    negators = {"not", "nahi", "na", "mat", "no", "never", "bilkul"}
    p_hit, n_hit = 0, 0
    for idx, tok in enumerate(toks):
        window = toks[max(0, idx - 2) : idx]
        negated = any(w in negators for w in window)
        if tok in pos:
            if negated: n_hit += 1
            else: p_hit += 1
        elif tok in neg:
            if negated: p_hit += 1
            else: n_hit += 1
    if p_hit > n_hit:
        label = "Positive (Accha)"
    elif n_hit > p_hit:
        label = "Negative (Kharab)"
    else:
        label = "Neutral (Samanya)"
    return {"label": label, "positive_words": p_hit, "negative_words": n_hit, "method": "rule_based"}


# ---------------- 5. AWAZ (AUDIO AI) LIBRARY ----------------

def awaz_banao(path: str = "tone.wav", freq: float = 440.0, duration: float = 0.5, sample_rate: int = 16000) -> str:
    sr = int(sample_rate)
    if sr <= 0 or float(duration) <= 0:
        raise ValueError("duration and integer sample_rate must be > 0")
    n_samples = int(float(duration) * sr)
    if n_samples < 1:
        raise ValueError("duration is too short to produce at least 1 audio sample")
    t = np.linspace(0, float(duration), n_samples, endpoint=False)
    signal = 0.5 * np.sin(2.0 * np.pi * float(freq) * t)
    pcm = (signal * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def awaz_lo(path: str) -> Dict[str, Any]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        channels = wf.getnchannels()
        raw = wf.readframes(n_frames)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return {"tensor": Tensor(arr[None, :], requires_grad=False), "sample_rate": sr, "duration_sec": round(len(arr) / sr, 3)}


def spectrogram(audio_data: Any, frame_size: int = 256, hop: int = 128) -> Tensor:
    frame_size, hop = int(frame_size), int(hop)
    if frame_size <= 0 or hop <= 0:
        raise ValueError("spectrogram frame_size and hop must be > 0")
    arr = audio_data["tensor"].data[0] if isinstance(audio_data, dict) else (audio_data.data.reshape(-1) if isinstance(audio_data, Tensor) else np.array(audio_data, dtype=np.float64).reshape(-1))
    if arr.size == 0:
        raise ValueError('Cannot compute spectrogram of empty audio')
    specs = []
    for start in range(0, max(1, len(arr) - frame_size + 1), hop):
        chunk = arr[start : start + frame_size]
        if len(chunk) < frame_size:
            chunk = np.pad(chunk, (0, frame_size - len(chunk)))
        mag = np.abs(np.fft.rfft(chunk * np.hanning(frame_size)))
        specs.append(mag)
    mat = np.stack(specs, axis=0) if specs else np.zeros((1, frame_size // 2 + 1))
    return Tensor(mat[None, None, :, :], requires_grad=False)  # (1, 1, T, F)


# ---------------- 6. WEB & MODEL API LIBRARY ----------------

def web_se_lo(url: str, timeout: int = 10) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "SutraLang/3.0"})
    with urllib.request.urlopen(req, timeout=int(timeout)) as resp:
        raw = resp.read().decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw


def web_bhejo(url: str, data: Any, timeout: int = 10) -> Any:
    payload = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "User-Agent": "SutraLang/3.0"}, method="POST")
    with urllib.request.urlopen(req, timeout=int(timeout)) as resp:
        raw = resp.read().decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw


class SutraModelServer:
    def __init__(self, model: Any, port: int = 8000):
        self.model = model
        self.port = int(port)
        self._server: Optional[http.server.HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, background: bool = True) -> int:
        model_ref = self.model

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                    x_in = body.get("input", body.get("X"))
                    if not isinstance(x_in, list) or len(x_in) == 0:
                        raise ValueError("input must be a non-empty list")
                    batch = [x_in] if not isinstance(x_in[0], list) else x_in
                except Exception as exc:
                    err_out = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(err_out)
                    return
                try:
                    pred = andaaza(model_ref, Tensor(batch))
                    out = json.dumps({"prediction": pred.to_list()}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(out)
                except Exception as exc:
                    err_out = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(err_out)

        self._server = http.server.HTTPServer(("127.0.0.1", self.port), Handler)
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


def model_api_banao(model: Any, port: int = 0) -> SutraModelServer:
    srv = SutraModelServer(model, port=port)
    srv.start(background=True)
    return srv


# ---------------- 7. SAMANTAR (CONCURRENCY / THREADING) ----------------

class SamantarTask:
    def __init__(self, fn, args):
        self._result = None
        self._error = None
        def _runner():
            try:
                self._result = fn(*args)
            except Exception as exc:
                self._error = exc
        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()

    def natija(self) -> Any:
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._result


def samantar_chalao(fn, *args) -> SamantarTask:
    if not callable(fn):
        raise ValueError("samantar.chalao() ko ek callable function chahiye.")
    return SamantarTask(fn, args)


# ---------------- 8. KHOJ (REGEX) LIBRARY ----------------

def khoj_milao(pattern: str, text: str) -> bool:
    return bool(re.search(str(pattern), str(text)))


def khoj_sab_nikalo(pattern: str, text: str) -> List[str]:
    return [m if isinstance(m, str) else m[0] for m in re.findall(str(pattern), str(text))]


def khoj_badlo(pattern: str, repl: str, text: str) -> str:
    return re.sub(str(pattern), str(repl), str(text))


# ---------------- 9. SYSTEM / OS LIBRARY ----------------

def system_platform() -> str:
    import platform
    return platform.system()


def system_cpu_count() -> int:
    return os.cpu_count() or 1


def system_env_lo(name: str, default: str = "") -> str:
    return os.environ.get(str(name), str(default))
