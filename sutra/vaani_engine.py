"""Conversational Hinglish AI & Auto-ML Engine for Sutra v3."""

import ast as py_ast
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from . import ai_engine as ai
from . import media_engine as media
from . import llm_engine as llm
from . import stdlib_extra as std


class AutoState:
    def __init__(self, base_dir: str = "."):
        self.base_dir = base_dir
        self.datasets: Dict[str, Dict[str, Any]] = {}
        self.models: Dict[str, Dict[str, Any]] = {}
        self.last_dataset: Optional[str] = None
        self.last_model: Optional[str] = None
        self.last_history: List[float] = []
        self.servers: List[std.SutraModelServer] = []
        self.llm_client = llm.LLMClient(provider="local_demo")

    def resolve_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.join(self.base_dir, path)


def _extract_quoted(text: str) -> List[str]:
    return re.findall(r'"([^"]*)"|\'([^\']*)\'', text)


def _quoted_strings(text: str) -> List[str]:
    return [a or b for a, b in _extract_quoted(text)]


HINGLISH_PATTERNS = [
    re.compile(r'^file\s+["\']([^"\']+)["\']\s+se\s+data\s+lo(?:\s+aur\s+target\s+["\']([^"\']+)["\'](?:\s+rakho)?)?$', re.I),
    re.compile(r'^(?:ek\s+)?model(?:\s+["\']([^"\']+)["\'])?\s+ko\s+(?:data\s+par\s+)?sikhao$', re.I),
    re.compile(r'^model(?:\s+["\']([^"\']+)["\'])?\s+se\s+andaaza\s+lagao\s+(\[.*\])(?:\s+par)?$', re.I),
    re.compile(r'^photo\s+["\']([^"\']+)["\']\s+banao(?:\s+(\w+)\s+jaisa)?$', re.I),
    re.compile(r'^photo\s+.*(?:vision\s+sikhao|pehchanna\s+sikhao)$', re.I),
    re.compile(r'^photo\s+["\']([^"\']+)["\']\s+ko\s+pehchano$', re.I),
    re.compile(r'^video\s+["\']([^"\']+)["\']\s+banao$', re.I),
    re.compile(r'^video\s+["\']([^"\']+)["\']\s+se\s+frames\s+nikalo$', re.I),
    re.compile(r'^ai\s+se\s+pucho\s+["\']([^"\']+)["\']$', re.I),
    re.compile(r'^model(?:\s+["\']([^"\']+)["\'])?\s+ko\s+["\']([^"\']+)["\']\s+mein\s+bachao$', re.I),
    # v3 Mandatory Library Conversational Commands:
    re.compile(r'^folder\s+["\']([^"\']+)["\']\s+ki\s+sabhi\s+files\s+dikhao$', re.I),
    re.compile(r'^json\s+["\']([^"\']+)["\']\s+padho$', re.I),
    re.compile(r'^chart\s+["\']([^"\']+)["\']\s+par\s+training\s+ka\s+graph\s+banao$', re.I),
    re.compile(r'^text\s+["\']([^"\']+)["\']\s+ka\s+sentiment\s+batao$', re.I),
    re.compile(r'^awaz\s+["\']([^"\']+)["\']\s+banao$', re.I),
    re.compile(r'^awaz\s+["\']([^"\']+)["\']\s+se\s+data\s+nikalo$', re.I),
    re.compile(r'^aaj\s+ki\s+tareekh\s+aur\s+samay\s+dikhao$', re.I),
    re.compile(r'^model(?:\s+["\']([^"\']+)["\'])?\s+ko\s+web\s+par\s+chalu\s+karo$', re.I),
]


def _clean_hinglish(line: str) -> str:
    s = line.strip().rstrip(".।")
    parts = re.split(r"('[^']*'|\"[^\"]*\")", s)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\s+", " ", parts[i])
    return "".join(parts).strip()

def is_hinglish_command(line: str) -> bool:
    s = _clean_hinglish(line)
    return any(p.match(s) for p in HINGLISH_PATTERNS)


def preprocess_hinglish_source(source: str) -> str:
    out_lines: List[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and is_hinglish_command(stripped):
            indent = line[: len(line) - len(line.lstrip(" \t"))]
            out_lines.append(f"{indent}__vaani__({_clean_hinglish(stripped)!r})")
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if source.endswith("\n") else "")


def try_execute_hinglish_line(line: str, state: AutoState, env_vars: Dict[str, Any]) -> Tuple[bool, Any]:
    raw = _clean_hinglish(line)
    if not raw or raw.startswith("//") or raw.startswith("#"):
        return False, None

    # 0. Load CSV dataset
    m_csv = HINGLISH_PATTERNS[0].match(raw)
    if m_csv:
        fpath = state.resolve_path(m_csv.group(1))
        target = m_csv.group(2) if m_csv.group(2) else -1
        ds = ai.csv_xy(fpath, target=target)
        norm = ai.normalize(ds["X"])
        split = ai.banto(norm["data"], ds["y"], test_size=0.2, seed=42)
        ds_info = {
            "X_raw": ds["X"], "X_norm": norm["data"],
            "min": np.array(norm["min"], dtype=np.float64),
            "max": np.array(norm["max"], dtype=np.float64),
            "y": ds["y"], "split": split, "headers": ds["headers"],
            "in_dim": ds["X"].shape[1], "out_dim": ds["y"].shape[1],
        }
        state.datasets["default"] = ds_info
        state.last_dataset = "default"
        env_vars["data"] = ds_info
        print(f"Data taiyar hai: {ds['X'].shape[0]} rows aur {ds['X'].shape[1]} features load kiye gaye.")
        return True, ds_info

    # 1. Auto-train tabular ML model
    m_train = HINGLISH_PATTERNS[1].match(raw)
    if m_train:
        mname = m_train.group(1) or "default"
        if state.last_dataset is None:
            raise ValueError('Pehle koi data load karein, jaise: file "data.csv" se data lo')
        ds = state.datasets[state.last_dataset]
        model = ai.Sequential([ai.Linear(ds["in_dim"], 16), ai.ReLU(), ai.Linear(16, ds["out_dim"])])
        sp = ds["split"]
        y_min = sp["y_train"].data.min(axis=0, keepdims=True)
        y_max = sp["y_train"].data.max(axis=0, keepdims=True)
        y_denom = np.where((y_max - y_min) == 0, 1.0, y_max - y_min)
        y_tr_scaled = ai.Tensor((sp["y_train"].data - y_min) / y_denom)
        res = ai.train_karo(model, sp["X_train"], y_tr_scaled, epochs=500, lr=0.03, loss="mse", optimizer="adam", verbose=False)
        test_pred_scaled = ai.andaaza(model, sp["X_test"]).data
        test_pred_unscaled = ai.Tensor(test_pred_scaled * y_denom + y_min)
        test_err = ai.mse_loss(test_pred_unscaled, sp["y_test"]).item()
        state.models[mname] = {
            "type": "tabular", "model": model,
            "min": ds["min"], "max": ds["max"],
            "y_min": y_min, "y_denom": y_denom,
            "history": res["history"],
        }
        state.last_model = mname
        state.last_history = res["history"]
        print(f"Model '{mname}' ne seekh liya! (Training Loss: {res['final_loss']:.2f}, Test Error: {test_err:.2f})")
        return True, model

    # 2. Predict with tabular model
    m_pred = HINGLISH_PATTERNS[2].match(raw)
    if m_pred:
        mname = m_pred.group(1) or state.last_model or "default"
        if mname not in state.models:
            raise ValueError(f"Model '{mname}' abhi train nahi hua hai.")
        minfo = state.models[mname]
        try:
            vals = np.array(py_ast.literal_eval(m_pred.group(2)), dtype=np.float64)
        except (ValueError, SyntaxError, TypeError) as exc:
            raise ValueError("Andaaza lagane ke liye sirf sankhya (numbers) ki list dein, jaise [1500, 3].") from exc
        if vals.ndim == 1:
            vals = vals[None, :]
        expected_f = minfo["min"].shape[1]
        if vals.shape[1] != expected_f:
            raise ValueError(f"Model '{mname}' ko {expected_f} features chahiye, aapne {vals.shape[1]} diye hain.")
        denom = np.where((minfo["max"] - minfo["min"]) == 0, 1.0, minfo["max"] - minfo["min"])
        scaled = (vals - minfo["min"]) / denom
        pred_raw = ai.andaaza(minfo["model"], ai.Tensor(scaled)).data
        if "y_denom" in minfo:
            pred_raw = pred_raw * minfo["y_denom"] + minfo["y_min"]
        out_val = float(pred_raw[0][0]) if pred_raw.shape[1] == 1 else pred_raw[0].tolist()
        print(f"Model '{mname}' ka andaaza: {round(out_val, 2) if isinstance(out_val, float) else out_val}")
        return True, out_val

    # 3. Create synthetic graphic/photo
    m_gph = HINGLISH_PATTERNS[3].match(raw)
    if m_gph:
        pname = state.resolve_path(m_gph.group(1))
        pat = (m_gph.group(2) or "gradient").lower()
        media.photo_bachao(media.graphic_banao(16, 16, pattern=pat), pname)
        print(f"Photo '{m_gph.group(1)}' ({pat}) taiyar hai.")
        return True, pname

    # 4. Auto-train Vision CNN on photos
    if HINGLISH_PATTERNS[4].match(raw):
        photos = _quoted_strings(raw)
        if len(photos) < 2:
            raise ValueError("Vision seekhne ke liye kam se kam 2 photos dein.")
        X_list, labels = [], []
        for p in photos:
            rp = state.resolve_path(p)
            if not os.path.exists(rp):
                raise FileNotFoundError(f"Photo '{p}' nahi mili.")
            t = media.photo_lo(rp, size=[16, 16])
            X_list.append(t.to_list()[0])
            labels.append(os.path.splitext(os.path.basename(p))[0])
        X = ai.Tensor(X_list)
        y = ai.one_hot(list(range(len(photos))), len(photos))
        cnn = ai.Sequential([ai.Conv2d(3, 4, 3, 1, 1), ai.ReLU(), ai.MaxPool2d(2, 2), ai.Flatten(), ai.Linear(256, len(photos))])
        res = ai.train_karo(cnn, X, y, epochs=60, lr=0.02, loss="cross_entropy", optimizer="adam", verbose=False)
        acc = ai.sachai(ai.andaaza(cnn, X), y)
        state.models["vision"] = {"type": "vision", "model": cnn, "labels": labels, "history": res["history"]}
        state.last_model = "vision"
        state.last_history = res["history"]
        print(f"Vision AI ne {len(photos)} photos seekh li! Accuracy: {acc * 100:.1f}%")
        return True, cnn

    # 5. Predict with Vision CNN
    m_vpred = HINGLISH_PATTERNS[5].match(raw)
    if m_vpred:
        if "vision" not in state.models:
            raise ValueError("Pehle vision model ko photos par sikhao.")
        minfo = state.models["vision"]
        t = media.photo_lo(state.resolve_path(m_vpred.group(1)), size=[16, 16])
        probs = ai.andaaza(minfo["model"], t).softmax(axis=-1).to_list()[0]
        best_idx = int(np.argmax(probs))
        label = minfo["labels"][best_idx]
        print(f"Yeh photo '{label}' jaisi lagti hai (Vishwas: {probs[best_idx] * 100:.1f}%).")
        return True, label

    # 6. Video create
    m_vid_make = HINGLISH_PATTERNS[6].match(raw)
    if m_vid_make:
        vpath = state.resolve_path(m_vid_make.group(1))
        frames = ai.Tensor([
            media.graphic_banao(32, 32, "gradient").to_list()[0],
            media.graphic_banao(32, 32, "circle").to_list()[0],
            media.graphic_banao(32, 32, "checker").to_list()[0],
        ])
        media.frames_se_video(frames, vpath, fps=4)
        print(f"Video '{m_vid_make.group(1)}' taiyar ho gaya.")
        return True, vpath

    # 7. Video extract frames
    m_vid_read = HINGLISH_PATTERNS[7].match(raw)
    if m_vid_read:
        vpath = state.resolve_path(m_vid_read.group(1))
        frames = media.video_se_frames(vpath, max_frames=16, size=[16, 16])
        env_vars["video_frames"] = frames
        print(f"Video se {frames.shape[0]} frames ({frames.shape[2]}x{frames.shape[3]}) nikal liye gaye.")
        return True, frames

    # 8. Ask AI directly
    m_ask = HINGLISH_PATTERNS[8].match(raw)
    if m_ask:
        ans = state.llm_client.ask(m_ask.group(1))
        print(f"AI Jawab: {ans}")
        return True, ans

    # 9. Save model conversationally
    m_save = HINGLISH_PATTERNS[9].match(raw)
    if m_save:
        mname = m_save.group(1) or state.last_model or "default"
        if mname not in state.models:
            raise ValueError(f"Model '{mname}' nahi mila.")
        path = state.resolve_path(m_save.group(2))
        ai.model_bachao(state.models[mname]["model"], path)
        print(f"Model '{mname}' ko '{m_save.group(2)}' mein surakshit rakh liya gaya.")
        return True, path

    # 10. Folder files list
    m_fld = HINGLISH_PATTERNS[10].match(raw)
    if m_fld:
        files = std.folder_files(state.resolve_path(m_fld.group(1)))
        env_vars["folder_files_list"] = files
        print(f"Folder '{m_fld.group(1)}' ki files: {files}")
        return True, files

    # 11. JSON read
    m_js = HINGLISH_PATTERNS[11].match(raw)
    if m_js:
        data = std.json_padho(state.resolve_path(m_js.group(1)))
        env_vars["json_data"] = data
        print(f"JSON '{m_js.group(1)}' padh liya gaya.")
        return True, data

    # 12. Chart training loss
    m_ch = HINGLISH_PATTERNS[12].match(raw)
    if m_ch:
        if not state.last_history:
            raise ValueError("Graph banane ke liye pehle koi model sikhao.")
        out_p = state.resolve_path(m_ch.group(1))
        std.loss_graph(state.last_history, out_path=out_p)
        print(f"Training graph '{m_ch.group(1)}' par ban gaya.")
        return True, out_p

    # 13. Text sentiment
    m_sent = HINGLISH_PATTERNS[13].match(raw)
    if m_sent:
        res = std.sentiment(m_sent.group(1))
        print(f"Text Sentiment: {res['label']}")
        return True, res

    # 14. Create audio WAV
    m_aw_mk = HINGLISH_PATTERNS[14].match(raw)
    if m_aw_mk:
        apath = state.resolve_path(m_aw_mk.group(1))
        std.awaz_banao(apath)
        print(f"Awaz file '{m_aw_mk.group(1)}' taiyar hai.")
        return True, apath

    # 15. Load audio WAV & extract spectrogram tensor
    m_aw_ld = HINGLISH_PATTERNS[15].match(raw)
    if m_aw_ld:
        apath = state.resolve_path(m_aw_ld.group(1))
        info = std.awaz_lo(apath)
        spec = std.spectrogram(info)
        env_vars["awaz_data"] = info
        env_vars["awaz_spec"] = spec
        print(f"Awaz '{m_aw_ld.group(1)}' load hui ({info['duration_sec']}s, Spectrogram shape: {spec.shape}).")
        return True, info

    # 16. Date & Time
    if HINGLISH_PATTERNS[16].match(raw):
        now_str = std.abhi()
        print(f"Aaj ki tareekh aur samay: {now_str}")
        return True, now_str

    # 17. Start local Model Web API
    m_web = HINGLISH_PATTERNS[17].match(raw)
    if m_web:
        mname = m_web.group(1) or state.last_model or "default"
        if mname not in state.models:
            raise ValueError(f"Model '{mname}' nahi mila.")
        srv = std.model_api_banao(state.models[mname]["model"], port=0)
        state.servers.append(srv)
        env_vars["api_port"] = srv.port
        print(f"Model '{mname}' web API par chalu ho gaya: http://127.0.0.1:{srv.port}")
        return True, srv

    return False, None
