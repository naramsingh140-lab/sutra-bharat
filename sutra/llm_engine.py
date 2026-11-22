"""LLM & Tool-Dispatcher Agent Pipeline Engine for Sutra v5.1."""

import inspect
import json
import os
import urllib.request
import urllib.error
from typing import Any, Callable, Dict, List, Optional


class LLMClient:
    def __init__(
        self,
        provider: str = "local_demo",
        model: str = "sutra-demo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if base_url:
            self.base_url = base_url.rstrip("/")
        elif self.provider == "ollama":
            self.base_url = "http://localhost:11434"
        else:
            self.base_url = "https://api.openai.com/v1"

    def ollama_check(self) -> Dict[str, Any]:
        """Check whether local Ollama server is reachable and if self.model is available."""
        url = f"{self.base_url}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                return {"running": True, "model_available": self.model in models, "models": models}
        except Exception as e:
            return {"running": False, "model_available": False, "error": str(e)}

    def ask(self, prompt: str, system: str = "You are a helpful AI assistant.") -> str:
        if self.provider == "local_demo":
            return f"[Demo Mode - Real LLM nahi hai | {system[:35]}] -> {prompt}"
        if self.provider == "ollama":
            return self._call_ollama(prompt, system)
        if self.provider == "openai":
            return self._call_openai(prompt, system)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_ollama(self, prompt: str, system: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "stream": False}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                msg = body.get("message", {})
                if not isinstance(msg, dict) or "content" not in msg:
                    return f"[Ollama Error: Unexpected response format: {body}]"
                return str(msg["content"])
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                return f"[Ollama Model '{self.model}' Not Found (HTTP 404): {err_body}]"
            return f"[Ollama HTTP {e.code} Error: {err_body}]"
        except urllib.error.URLError as e:
            return f"[Ollama Server Unreachable: {e.reason}]"
        except json.JSONDecodeError as e:
            return f"[Ollama Malformed JSON Response: {e}]"

    def _call_openai(self, prompt: str, system: str) -> str:
        if not self.api_key:
            return "[OpenAI Error: API key missing]"
        url = f"{self.base_url}/chat/completions"
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices:
                    return f"[OpenAI Error: Missing choices in response: {body}]"
                return str(choices[0].get("message", {}).get("content", ""))
        except urllib.error.HTTPError as e:
            return f"[OpenAI HTTP {e.code} Error: {e.read().decode('utf-8', errors='replace')}]"
        except urllib.error.URLError as e:
            return f"[OpenAI Connection Error: {e.reason}]"
        except json.JSONDecodeError as e:
            return f"[OpenAI Malformed JSON Response: {e}]"


def saancha(template: str, variables: Dict[str, Any]) -> str:
    res = template
    for k, v in variables.items():
        res = res.replace("{" + str(k) + "}", str(v))
    return res


class AIAgent:
    """Rule-based Keyword Tool Dispatcher (uses Demo or Configured LLM for final summary)."""

    def __init__(self, naam: str, bhumika: str, tools: Optional[Dict[str, Callable[..., Any]]] = None, llm: Optional[LLMClient] = None):
        self.naam = naam
        self.bhumika = bhumika
        self.tools = tools or {}
        for tname, fn in self.tools.items():
            if not callable(fn):
                raise ValueError(f"Tool '{tname}' must be callable")
        self.llm = llm or LLMClient(provider="local_demo")

    def run(self, kaam_text: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tool_outputs: Dict[str, Any] = {}
        t_low = kaam_text.lower()
        for tname, fn in self.tools.items():
            if tname.lower() in t_low or len(self.tools) == 1:
                arg = context.get(tname, kaam_text) if isinstance(context, dict) else kaam_text
                try:
                    sig = inspect.signature(fn)
                    req_params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
                    if len(req_params) > 1 and not (isinstance(arg, (list, tuple)) and len(arg) == len(req_params)):
                        raise ValueError(f"Tool '{tname}' ko {len(req_params)} arguments chahiye ({[p.name for p in req_params]})")
                    if len(sig.parameters) == 0:
                        tool_outputs[tname] = fn()
                    elif len(req_params) > 1 and isinstance(arg, (list, tuple)):
                        tool_outputs[tname] = fn(*arg)
                    else:
                        tool_outputs[tname] = fn(arg)
                except Exception as e:
                    tool_outputs[tname] = f"[Tool Error: {e}]"
        ans = self.llm.ask(f"Task: {kaam_text}\nTool Results: {json.dumps(tool_outputs, default=str)}", system=self.bhumika)
        return {
            "agent": self.naam,
            "dispatcher_mode": "keyword_match",
            "tools_used": list(tool_outputs.keys()),
            "tool_outputs": tool_outputs,
            "answer": ans,
        }
