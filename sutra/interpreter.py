import inspect
import asyncio
import textwrap
"""Interpreter for Sutra v2 Language (Supports both Conversational Hinglish & Structured AI Code)."""

import math
import os
from typing import Any, Callable, Dict, List, Optional
from . import ast_nodes as ast
from .lexer import Lexer
from .parser import Parser
from . import ai_engine as ai
from . import media_engine as media
from . import llm_engine as llm
from . import vaani_engine as vaani
from . import stdlib_extra as std
from . import khata_lib as khata
from . import talika_lib as talika
from . import ankganit_lib as ankganit
from . import bharat_lib as bharat
from . import fast_compiler as fast
from . import modern_libs as mod


class RuntimeErrorSutra(Exception):
    def __init__(self, message: str, line: int = 0, col: int = 0, filename: str = "<stdin>"):
        loc = f"[{filename}:{line}:{col}] " if line else ""
        super().__init__(f"Sutra Error {loc}Runtime Error: {message}")


class ReturnSignal(Exception):
    def __init__(self, value: Any):
        self.value = value


class BreakSignal(Exception):
    pass


class ContinueSignal(Exception):
    pass


class Environment:
    def __init__(self, parent: Optional["Environment"] = None):
        self.parent = parent
        self.vars: Dict[str, Any] = {}

    def define(self, name: str, value: Any) -> Any:
        self.vars[name] = value
        return value

    def get(self, name: str, line: int = 0, col: int = 0) -> Any:
        if name in self.vars:
            return self.vars[name]
        if self.parent is not None:
            return self.parent.get(name, line, col)
        raise RuntimeErrorSutra(f"Undefined variable '{name}'", line, col)

    def assign(self, name: str, value: Any) -> Any:
        if name in self.vars:
            self.vars[name] = value
            return value
        if self.parent is not None:
            return self.parent.assign(name, value)
        self.vars[name] = value
        return value


def _contains_yield(stmts: List[ast.Node]) -> bool:
    for s in stmts:
        if isinstance(s, ast.YieldStmt):
            return True
        if isinstance(s, ast.IfStmt):
            if any(_contains_yield(b) for _, b in s.cases) or (s.else_body and _contains_yield(s.else_body)):
                return True
        if isinstance(s, (ast.WhileStmt, ast.ForEachStmt)):
            if _contains_yield(s.body):
                return True
        if isinstance(s, ast.TryCatchStmt):
            if _contains_yield(s.try_body) or _contains_yield(s.catch_body) or _contains_yield(getattr(s, "finally_body", None) or []):
                return True
    return False


class SutraAsyncFunction:
    def __init__(self, node: ast.AsyncFuncDef, closure: Environment, interpreter: "Interpreter"):
        self.node = node
        self.closure = closure
        self.interpreter = interpreter

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        param_names = [p for p, _ in self.node.params]
        if len(args) > len(param_names):
            raise RuntimeErrorSutra(f"Too many arguments for '{self.node.name}'", self.node.line, self.node.col)
        for k in kwargs:
            if k not in param_names:
                raise RuntimeErrorSutra(f"Unexpected keyword argument '{k}' in '{self.node.name}'", self.node.line, self.node.col)
        env = Environment(parent=self.closure)
        for i, (pname, default_node) in enumerate(self.node.params):
            if i < len(args):
                if pname in kwargs:
                    raise RuntimeErrorSutra(f"Multiple values for argument '{pname}' in '{self.node.name}'", self.node.line, self.node.col)
                env.define(pname, args[i])
            elif pname in kwargs:
                env.define(pname, kwargs[pname])
            elif default_node is not None:
                env.define(pname, self.interpreter.eval_expr(default_node, self.closure))
            else:
                raise RuntimeErrorSutra(f"Missing argument '{pname}'", self.node.line, self.node.col)
        try:
            await self.interpreter.exec_async_block(self.node.body, env)
        except ReturnSignal as ret:
            return ret.value
        return None


class SutraFunction:
    def __init__(self, node: ast.FuncDef, closure: Environment, interpreter: "Interpreter"):
        self.node = node
        self.closure = closure
        self.interpreter = interpreter

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        param_names = [p for p, _ in self.node.params]
        vararg_name = getattr(self.node, "vararg", None)
        kwarg_name = getattr(self.node, "kwarg", None)
        if not vararg_name and len(args) > len(param_names):
            raise RuntimeErrorSutra(f"Too many arguments for '{self.node.name}': expected {len(param_names)}, got {len(args)}", self.node.line, self.node.col)
        extra_kwargs = {}
        for k in kwargs:
            if k not in param_names:
                if kwarg_name:
                    extra_kwargs[k] = kwargs[k]
                else:
                    raise RuntimeErrorSutra(f"Unexpected keyword argument '{k}' in '{self.node.name}'", self.node.line, self.node.col)
        env = Environment(parent=self.closure)
        for i, (pname, default_node) in enumerate(self.node.params):
            if i < len(args):
                if pname in kwargs:
                    raise RuntimeErrorSutra(f"Multiple values for argument '{pname}' in '{self.node.name}'", self.node.line, self.node.col)
                env.define(pname, args[i])
            elif pname in kwargs:
                env.define(pname, kwargs[pname])
            elif default_node is not None:
                env.define(pname, self.interpreter.eval_expr(default_node, self.closure))
            else:
                raise RuntimeErrorSutra(f"Missing argument '{pname}' in '{self.node.name}'", self.node.line, self.node.col)
        if vararg_name:
            env.define(vararg_name, list(args[len(param_names):]))
        if kwarg_name:
            env.define(kwarg_name, extra_kwargs)
        if _contains_yield(self.node.body):
            return self.interpreter.exec_gen_block(self.node.body, env)
        try:
            self.interpreter.exec_block(self.node.body, env)
        except ReturnSignal as ret:
            return ret.value
        return None


class SutraInstance:
    def __init__(self, cls: "SutraClass"):
        self._cls = cls
        self._fields: Dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._fields:
            return self._fields[name]
        method_fn = self._cls.lookup_method(name)
        if method_fn is not None:
            return lambda *args, **kwargs: method_fn(self, *args, **kwargs)
        raise AttributeError(f"'{self._cls.name}' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            self._fields[name] = value

    def __repr__(self) -> str:
        return f"<{self._cls.name} object>"


class SutraSuper:
    def __init__(self, cls: "SutraClass", inst: SutraInstance):
        self._cls = cls
        self._inst = inst

    def __getattr__(self, name: str) -> Any:
        if self._cls.parent is not None:
            m = self._cls.parent.lookup_method(name)
            if m is not None:
                return lambda *args, **kwargs: m(self._inst, *args, **kwargs)
        raise AttributeError(f"Parent class has no method '{name}'")


class SutraLambda:
    def __init__(self, node: ast.LambdaExpr, closure: Environment, interpreter: "Interpreter"):
        self.node = node
        self.closure = closure
        self.interpreter = interpreter

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self.node.params):
            raise RuntimeErrorSutra(f"chhota_kaam expected {len(self.node.params)} args, got {len(args)}", self.node.line, self.node.col)
        env = Environment(parent=self.closure)
        for p, v in zip(self.node.params, args):
            env.define(p, v)
        return self.interpreter.eval_expr(self.node.body, env)


class SutraClass:
    def __init__(self, name: str, methods: Dict[str, SutraFunction], parent: Optional["SutraClass"] = None):
        self.name = name
        self.methods = methods
        self.parent = parent

    def lookup_method(self, name: str) -> Optional[SutraFunction]:
        if name in self.methods:
            return self.methods[name]
        if self.parent is not None:
            return self.parent.lookup_method(name)
        return None

    def __call__(self, *args: Any, **kwargs: Any) -> SutraInstance:
        inst = SutraInstance(self)
        init_fn = self.lookup_method("shuru")
        if init_fn is not None:
            init_fn(inst, *args, **kwargs)
        elif args or kwargs:
            raise RuntimeErrorSutra(f"Class '{self.name}' takes no constructor arguments without 'shuru'")
        return inst

    def __repr__(self) -> str:
        return f"<kaksha {self.name}>"


class ModuleNamespace:
    def __init__(self, name: str, exports: Dict[str, Any]):
        self._name = name
        for k, v in exports.items():
            setattr(self, k, v)


class Interpreter:
    def __init__(self, base_dir: str = "."):
        self.base_dir = os.path.abspath(base_dir)
        self.global_env = Environment()
        self.active_llm = llm.LLMClient(provider="local_demo")
        self.auto_state = vaani.AutoState(base_dir=self.base_dir)
        self._loaded_modules: Dict[str, ModuleNamespace] = {}
        self._loading_modules: set = set()
        self._register_builtins()

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_dir, path)

    def _register_builtins(self) -> None:
        g = self.global_env
        g.define("lambai", len)
        g.define("len", len)
        g.define("range", lambda *a: list(range(*[int(x) for x in a])))
        g.define("ginti", lambda *a: list(range(*[int(x) for x in a])))
        g.define("ank", int)
        g.define("dashamlav", float)
        g.define("shabd", str)
        g.define("str", str)
        g.define("jodo", lambda lst, item: lst.append(item) or lst)
        g.define("round", round)
        g.define("abs", abs)
        g.define("max", max)
        g.define("min", min)
        g.define("sum", sum)

        def _vaani_exec(cmd_line: str) -> Any:
            handled, res = vaani.try_execute_hinglish_line(cmd_line, self.auto_state, self.global_env.vars)
            if not handled:
                raise RuntimeErrorSutra(f"Samajh nahi aaya: {cmd_line}")
            return res

        g.define("__vaani__", _vaani_exec)

        # AI / Deep Learning / GPU
        g.define("gpu_check", ai.gpu_check)
        g.define("tensor", lambda data, grad=False: ai.Tensor(data, requires_grad=bool(grad)))
        g.define("Linear", ai.Linear)
        g.define("Conv2d", ai.Conv2d)
        g.define("MaxPool2d", ai.MaxPool2d)
        g.define("Flatten", ai.Flatten)
        g.define("SelfAttention", ai.SelfAttention)
        g.define("ReLU", ai.ReLU)
        g.define("Sigmoid", ai.Sigmoid)
        g.define("Tanh", ai.Tanh)
        g.define("Softmax", ai.Softmax)
        g.define("model_banao", lambda layers: ai.Sequential(layers))
        g.define("SGD", ai.SGD)
        g.define("Adam", ai.Adam)
        g.define("mse_loss", ai.mse_loss)
        g.define("cross_entropy_loss", ai.cross_entropy_loss)
        g.define("train_karo", ai.train_karo)
        g.define("andaaza", ai.andaaza)
        g.define("sachai", ai.sachai)
        g.define("model_bachao", lambda m, path: ai.model_bachao(m, self._resolve(path)))
        g.define("model_uthao", lambda path: ai.model_uthao(self._resolve(path)))
        g.define("batch_banao", ai.batch_banao)

        # File, Samay, Chart, Shabd, Awaz, Web
        g.define("folder_files", lambda path=".": std.folder_files(self._resolve(path)))
        g.define("file_hai", lambda path: std.file_hai(self._resolve(path)))
        g.define("file_padho", lambda path: std.file_padho(self._resolve(path)))
        g.define("file_likho", lambda path, text: std.file_likho(self._resolve(path), text))
        g.define("json_padho", lambda path: std.json_padho(self._resolve(path)))
        g.define("json_likho", lambda path, data: std.json_likho(self._resolve(path), data))
        g.define("abhi", std.abhi)
        g.define("tareekh", std.tareekh)
        g.define("ghadi", std.ghadi)
        g.define("ruko_second", std.ruko_second)
        g.define("timer_shuru", std.timer_shuru)
        g.define("timer_band", std.timer_band)
        g.define("loss_graph", lambda h, out_path="loss.png", title="Sutra Training Loss": std.loss_graph(h, self._resolve(out_path), title))
        g.define("bar_chart", lambda labels, values, out_path="bar.png", title="Sutra Bar Chart": std.bar_chart(labels, values, self._resolve(out_path), title))
        g.define("line_chart", lambda x, y, out_path="line.png", title="Sutra Line Chart": std.line_chart(x, y, self._resolve(out_path), title))
        g.define("shabd_saaf", std.shabd_saaf)
        g.define("tukde_karo", std.tukde_karo)
        g.define("vocab_banao", std.vocab_banao)
        g.define("text_se_tensor", std.text_se_tensor)
        g.define("sentiment", std.sentiment)
        g.define("awaz_banao", lambda path="tone.wav", freq=440.0, duration=0.5: std.awaz_banao(self._resolve(path), freq, duration))
        g.define("awaz_lo", lambda path: std.awaz_lo(self._resolve(path)))
        g.define("spectrogram", std.spectrogram)
        g.define("web_se_lo", std.web_se_lo)
        g.define("web_bhejo", std.web_bhejo)
        g.define("model_api_banao", std.model_api_banao)

        # Khata (Database), Talika (Tables), Ankganit (Classic ML & Stats)
        g.define("khata_kholo", lambda path: khata.khata_kholo(self._resolve(path)))
        g.define("talika_lo", lambda path: talika.talika_lo(self._resolve(path)))
        g.define("talika_banao", talika.talika_banao)
        g.define("ausat", ankganit.ausat)
        g.define("madhyika", ankganit.madhyika)
        g.define("bikhrao", ankganit.bikhrao)
        g.define("sambandh", ankganit.sambandh)
        g.define("KNNClassifier", ankganit.KNNClassifier)
        g.define("KMeans", ankganit.KMeans)
        g.define("DecisionTree", ankganit.DecisionTree)
        g.define("samantar_chalao", std.samantar_chalao)
        g.define("khoj_milao", std.khoj_milao)
        g.define("khoj_sab_nikalo", std.khoj_sab_nikalo)
        g.define("khoj_badlo", std.khoj_badlo)
        g.define("system_platform", std.system_platform)
        g.define("system_cpu_count", std.system_cpu_count)
        g.define("system_env_lo", std.system_env_lo)
        g.define("ginti_saath", lambda it: list(enumerate(it)))
        g.define("jodi", lambda *its: [list(x) for x in zip(*its)])
        g.define("sab", all)
        g.define("koi", any)
        g.define("chhanto_list", lambda fn, it: [x for x in it if fn(x)])
        g.define("badlo_list", lambda fn, it: [fn(x) for x in it])
        g.define("samuh", set)
        g.define("sorted", sorted)
        g.define("enumerate", lambda it, start=0: list(enumerate(it, start)))
        g.define("map", lambda fn, *its: list(map(fn, *its)))
        g.define("filter", lambda fn, it: list(filter(fn, it)))
        g.define("zip", lambda *its: list(zip(*its)))
        g.define("open", open)
        g.define("isinstance", isinstance)
        g.define("min", min)
        g.define("max", max)
        g.define("sum", sum)
        g.define("abs", abs)
        g.define("round", round)
        g.define("chr", chr)
        g.define("ord", ord)
        g.define("hex", hex)
        g.define("bin", bin)
        import importlib as _importlib
        g.define("py_laao", lambda name: _importlib.import_module(str(name)))
        g.define("tez_chalao", lambda src: fast.tez_chalao(src, self.global_env.vars))
        g.define("rupaye", bharat.rupaye)
        g.define("gst_jodo", bharat.gst_jodo)
        g.define("gst_nikalo", bharat.gst_nikalo)
        g.define("emi_hisab", bharat.emi_hisab)
        g.define("shabdon_mein", bharat.shabdon_mein)
        g.define("pin_check", bharat.pin_check)
        g.define("phone_check", bharat.phone_check)
        def _agla_safe(gen, *default):
            if len(default) > 1:
                raise TypeError("agla() takes at most 2 arguments")
            try:
                return next(gen)
            except StopIteration as e:
                if len(default) == 1:
                    return default[0]
                raise RuntimeErrorSutra("Generator khatam ho chuka hai (no more items)") from e
        g.define("agla", _agla_safe)
        g.define("purn_bhag", lambda a, b: a // b)
        g.define("floor_div", lambda a, b: a // b)
        g.define("chalao_asinc", lambda coro: asyncio.run(coro))
        g.define("ek_saath", lambda *coros: asyncio.gather(*coros))
        g.define("asinc_ruko", lambda sec: asyncio.sleep(float(sec)))

        # Modern Libraries: gyan, kagaz, jaal_web, suraksha, web_app_banao
        g.define("gyan_banao", mod.gyan_banao)
        g.define("excel_likho", lambda path, rows, sheet="Sheet1": mod.excel_likho(self._resolve(path), rows, sheet))
        g.define("excel_padho", lambda path, sheet=None: mod.excel_padho(self._resolve(path), sheet))
        g.define("pdf_padho", lambda path: mod.pdf_padho(self._resolve(path)))
        g.define("pdf_jodo", lambda paths, out_path: mod.pdf_jodo([self._resolve(p) for p in paths], self._resolve(out_path)))
        g.define("html_se_nikalo", mod.html_se_nikalo)
        g.define("html_links", mod.html_links)
        g.define("html_text", mod.html_text)
        g.define("hash_karo", mod.hash_karo)
        g.define("password_banao", mod.password_banao)
        g.define("password_jaanch", mod.password_jaanch)
        g.define("token_banao", mod.token_banao)
        g.define("web_app_banao", mod.web_app_banao)

        # Vision & Video
        g.define("photo_lo", lambda path, size=None: media.photo_lo(self._resolve(path), size=size))
        g.define("photo_bachao", lambda t, path: media.photo_bachao(t, self._resolve(path)))
        g.define("photo_badlo", media.photo_badlo)
        g.define("graphic_banao", media.graphic_banao)
        g.define("video_se_frames", lambda path, max_frames=16, size=None: media.video_se_frames(self._resolve(path), max_frames=max_frames, size=size))
        g.define("frames_se_video", lambda f, out_path, fps=12: media.frames_se_video(f, self._resolve(out_path), fps=fps))

        # Data
        g.define("csv_lo", lambda path, has_header=True: ai.csv_lo(self._resolve(path), has_header=has_header))
        g.define("csv_xy", lambda path, target=-1: ai.csv_xy(self._resolve(path), target=target))
        g.define("normalize", ai.normalize)
        g.define("standardize", ai.standardize)
        g.define("banto", ai.banto)
        g.define("one_hot", ai.one_hot)

        # LLM & Agents
        def llm_jodo(provider="local_demo", model="sutra-local", api_key=None, base_url=None):
            self.active_llm = llm.LLMClient(provider=provider, model=model, api_key=api_key, base_url=base_url)
            self.auto_state.llm_client = self.active_llm
            return self.active_llm

        g.define("llm_jodo", llm_jodo)
        g.define("pucho", lambda prompt, system="You are a helpful AI assistant.": self.active_llm.ask(prompt, system))
        g.define("saancha", llm.saancha)
        g.define("agent_banao", lambda naam, bhumika, tools=None: llm.AIAgent(naam=naam, bhumika=bhumika, tools=tools, llm=self.active_llm))
        g.define("agent_chalao", lambda agent, kaam_text, context=None: agent.run(kaam_text, context=context))

    def _get_builtin_module(self, mod_name: str) -> Optional[ModuleNamespace]:
        modules = {
            "ai": ["gpu_check", "tensor", "Linear", "Conv2d", "MaxPool2d", "Flatten", "SelfAttention", "ReLU", "Sigmoid", "Tanh", "Softmax", "model_banao", "SGD", "Adam", "mse_loss", "cross_entropy_loss", "train_karo", "andaaza", "sachai", "model_bachao", "model_uthao", "batch_banao"],
            "vision": ["photo_lo", "photo_bachao", "photo_badlo", "graphic_banao"],
            "video": ["video_se_frames", "frames_se_video"],
            "data": ["csv_lo", "csv_xy", "normalize", "standardize", "banto", "one_hot"],
            "llm": ["llm_jodo", "pucho", "saancha", "agent_banao", "agent_chalao"],
            "file": ["folder_files", "file_hai", "file_padho", "file_likho", "json_padho", "json_likho"],
            "samay": ["abhi", "tareekh", "ghadi", "ruko_second", "timer_shuru", "timer_band"],
            "chart": ["loss_graph", "bar_chart", "line_chart"],
            "bhasha": ["shabd_saaf", "tukde_karo", "vocab_banao", "text_se_tensor", "sentiment"],
            "awaz": ["awaz_banao", "awaz_lo", "spectrogram"],
            "web": ["web_se_lo", "web_bhejo", "model_api_banao", "web_app_banao"],
            "gyan": ["gyan_banao"],
            "kagaz": ["excel_likho", "excel_padho", "pdf_padho", "pdf_jodo"],
            "jaal_web": ["html_se_nikalo", "html_links", "html_text"],
            "suraksha": ["hash_karo", "password_banao", "password_jaanch", "token_banao"],
            "khata": ["khata_kholo"],
            "talika": ["talika_lo", "talika_banao"],
            "ankganit": ["ausat", "madhyika", "bikhrao", "sambandh", "KNNClassifier", "KMeans", "DecisionTree"],
            "samantar": ["samantar_chalao"],
            "khoj": ["khoj_milao", "khoj_sab_nikalo", "khoj_badlo"],
            "system": ["system_platform", "system_cpu_count", "system_env_lo"],
            "bharat": ["rupaye", "gst_jodo", "gst_nikalo", "emi_hisab", "shabdon_mein", "pin_check", "phone_check"],
            "math": None,
        }
        if mod_name == "math":
            return ModuleNamespace("math", {"pi": math.pi, "e": math.e, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log, "exp": math.exp})
        if mod_name == "nlp": mod_name = "bhasha"
        if mod_name == "samantar":
            return ModuleNamespace("samantar", {"chalao": self.global_env.get("samantar_chalao")})
        if mod_name == "khoj":
            return ModuleNamespace("khoj", {"milao": self.global_env.get("khoj_milao"), "sab_nikalo": self.global_env.get("khoj_sab_nikalo"), "badlo": self.global_env.get("khoj_badlo")})
        if mod_name == "system":
            return ModuleNamespace("system", {"platform": self.global_env.get("system_platform"), "cpu_count": self.global_env.get("system_cpu_count"), "env_lo": self.global_env.get("system_env_lo")})
        if mod_name in modules:
            return ModuleNamespace(mod_name, {k: self.global_env.get(k) for k in modules[mod_name]})
        return None

    def run(self, source: str, filename: str = "<stdin>") -> Any:
        if filename != "<stdin>":
            self.base_dir = os.path.dirname(os.path.abspath(filename))
            self.auto_state.base_dir = self.base_dir
        processed = vaani.preprocess_hinglish_source(textwrap.dedent(source))
        tokens = Lexer(processed).tokenize()
        program = Parser(tokens).parse()
        try:
            return self.exec_block(program.statements, self.global_env)
        except ReturnSignal as e:
            raise RuntimeErrorSutra("'wapas' sirf function (kaam) ke andar use kar sakte hain") from e
        except BreakSignal as e:
            raise RuntimeErrorSutra("'roko' sirf loop ke andar use kar sakte hain") from e
        except ContinueSignal as e:
            raise RuntimeErrorSutra("'aage' sirf loop ke andar use kar sakte hain") from e

    def exec_gen_block(self, stmts: List[ast.Node], env: Environment):
        for s in stmts:
            if isinstance(s, ast.YieldStmt):
                yield (self.eval_expr(s.value, env) if s.value is not None else None)
            elif isinstance(s, ast.IfStmt):
                matched = False
                for cond_n, body in s.cases:
                    if self.eval_expr(cond_n, env):
                        yield from self.exec_gen_block(body, env)
                        matched = True
                        break
                if not matched and s.else_body is not None:
                    yield from self.exec_gen_block(s.else_body, env)
            elif isinstance(s, ast.WhileStmt):
                while self.eval_expr(s.condition, env):
                    try:
                        yield from self.exec_gen_block(s.body, env)
                    except ContinueSignal:
                        continue
                    except BreakSignal:
                        break
            elif isinstance(s, ast.ForEachStmt):
                for item in self.eval_expr(s.iterable, env):
                    env.define(s.var_name, item)
                    try:
                        yield from self.exec_gen_block(s.body, env)
                    except ContinueSignal:
                        continue
                    except BreakSignal:
                        break
            elif isinstance(s, ast.TryCatchStmt):
                try:
                    try:
                        yield from self.exec_gen_block(s.try_body, env)
                    except (ReturnSignal, BreakSignal, ContinueSignal):
                        raise
                    except Exception as exc:
                        if s.catch_body:
                            if s.err_name:
                                env.define(s.err_name, str(exc))
                            yield from self.exec_gen_block(s.catch_body, env)
                        else:
                            raise
                finally:
                    if getattr(s, "finally_body", None):
                        yield from self.exec_gen_block(s.finally_body, env)
            elif isinstance(s, ast.ReturnStmt):
                return
            else:
                self.exec_stmt(s, env)

    async def eval_async_expr(self, node: ast.Node, env: Environment) -> Any:
        if isinstance(node, ast.AwaitExpr):
            val = await self.eval_async_expr(node.expr, env)
            if not inspect.isawaitable(val):
                raise RuntimeErrorSutra(f"'{type(val).__name__}' par 'intezar' nahi chala sakte", node.line, node.col)
            return await val
        if isinstance(node, ast.BinaryOp):
            if node.op == "and":
                return (await self.eval_async_expr(node.left, env)) and (await self.eval_async_expr(node.right, env))
            if node.op == "or":
                return (await self.eval_async_expr(node.left, env)) or (await self.eval_async_expr(node.right, env))
            l = await self.eval_async_expr(node.left, env)
            r = await self.eval_async_expr(node.right, env)
            ops = {"+": lambda a,b: a+b, "-": lambda a,b: a-b, "*": lambda a,b: a*b, "/": lambda a,b: a/b, "%": lambda a,b: a%b, "**": lambda a,b: a**b, "@": lambda a,b: a@b, "==": lambda a,b: a==b, "!=": lambda a,b: a!=b, "<": lambda a,b: a<b, "<=": lambda a,b: a<=b, ">": lambda a,b: a>b, ">=": lambda a,b: a>=b}
            return ops[node.op](l, r)
        if isinstance(node, ast.UnaryOp):
            v = await self.eval_async_expr(node.operand, env)
            return -v if node.op == "-" else (+v if node.op == "+" else not v)
        if isinstance(node, ast.ListLit):
            return [await self.eval_async_expr(e, env) for e in node.elements]
        if isinstance(node, ast.CallExpr):
            callee = await self.eval_async_expr(node.callee, env)
            args = [await self.eval_async_expr(a, env) for a in node.args]
            kwargs = {k: await self.eval_async_expr(v, env) for k, v in node.kwargs}
            return callee(*args, **kwargs)
        return self.eval_expr(node, env)

    async def exec_async_block(self, stmts: List[ast.Node], env: Environment) -> Any:
        last = None
        for s in stmts:
            if isinstance(s, ast.VarDecl):
                last = env.define(s.name, await self.eval_async_expr(s.value, env))
            elif isinstance(s, ast.AssignStmt):
                val = await self.eval_async_expr(s.value, env)
                last = self._exec_assign(s.target, s.op, val, env, s.line, s.col)
            elif isinstance(s, ast.ReturnStmt):
                val = await self.eval_async_expr(s.value, env) if s.value is not None else None
                raise ReturnSignal(val)
            elif isinstance(s, ast.ExprStmt):
                last = await self.eval_async_expr(s.expr, env)
            elif isinstance(s, ast.IfStmt):
                matched = False
                for cond_n, body in s.cases:
                    if await self.eval_async_expr(cond_n, env):
                        await self.exec_async_block(body, env)
                        matched = True
                        break
                if not matched and s.else_body is not None:
                    await self.exec_async_block(s.else_body, env)
            elif isinstance(s, ast.WhileStmt):
                while await self.eval_async_expr(s.condition, env):
                    try:
                        await self.exec_async_block(s.body, env)
                    except ContinueSignal:
                        continue
                    except BreakSignal:
                        break
            elif isinstance(s, ast.ForEachStmt):
                for item in await self.eval_async_expr(s.iterable, env):
                    env.define(s.var_name, item)
                    try:
                        await self.exec_async_block(s.body, env)
                    except ContinueSignal:
                        continue
                    except BreakSignal:
                        break
            elif isinstance(s, ast.TryCatchStmt):
                try:
                    try:
                        await self.exec_async_block(s.try_body, env)
                    except (ReturnSignal, BreakSignal, ContinueSignal):
                        raise
                    except Exception as exc:
                        if s.catch_body:
                            if s.err_name:
                                env.define(s.err_name, str(exc))
                            await self.exec_async_block(s.catch_body, env)
                        else:
                            raise
                finally:
                    if getattr(s, "finally_body", None):
                        await self.exec_async_block(s.finally_body, env)
            else:
                last = self.exec_stmt(s, env)
        return last

    def exec_block(self, stmts: List[ast.Node], env: Environment) -> Any:
        last = None
        for s in stmts:
            last = self.exec_stmt(s, env)
        return last

    def exec_stmt(self, node: ast.Node, env: Environment) -> Any:
        if isinstance(node, ast.VarDecl):
            return env.define(node.name, self.eval_expr(node.value, env))
        if isinstance(node, ast.UnpackVarDecl):
            vals = list(self.eval_expr(node.value, env))
            if len(vals) != len(node.names):
                raise RuntimeErrorSutra(f"Expected {len(node.names)} values to unpack, got {len(vals)}", node.line, node.col)
            for nm, vv in zip(node.names, vals):
                env.define(nm, vv)
            return vals
        if isinstance(node, ast.RaiseStmt):
            msg = self.eval_expr(node.value, env) if node.value is not None else "Sutra Error raised"
            raise RuntimeErrorSutra(str(msg), node.line, node.col)
        if isinstance(node, ast.WithStmt):
            ctx = self.eval_expr(node.expr, env)
            entered = ctx.__enter__() if hasattr(ctx, "__enter__") else ctx
            if node.var_name:
                env.define(node.var_name, entered)
            try:
                return self.exec_block(node.body, env)
            finally:
                if hasattr(ctx, "__exit__"):
                    ctx.__exit__(None, None, None)
        if isinstance(node, ast.AssignStmt):
            return self._exec_assign(node.target, node.op, self.eval_expr(node.value, env), env, node.line, node.col)
        if isinstance(node, ast.PrintStmt):
            vals = [self.eval_expr(e, env) for e in node.expressions]
            print(*[self._format_val(v) for v in vals])
            return None
        if isinstance(node, ast.IfStmt):
            for cond_n, body in node.cases:
                if self.eval_expr(cond_n, env):
                    return self.exec_block(body, env)
            if node.else_body is not None:
                return self.exec_block(node.else_body, env)
            return None
        if isinstance(node, ast.WhileStmt):
            while self.eval_expr(node.condition, env):
                try:
                    self.exec_block(node.body, env)
                except ContinueSignal:
                    continue
                except BreakSignal:
                    break
            return None
        if isinstance(node, ast.ForEachStmt):
            iterable_val = self.eval_expr(node.iterable, env)
            try:
                it_obj = iter(iterable_val)
            except TypeError as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
            for item in it_obj:
                if getattr(node, "var_names", None):
                    vals = list(item)
                    if len(vals) != len(node.var_names):
                        raise RuntimeErrorSutra(f"Expected {len(node.var_names)} values to unpack, got {len(vals)}", node.line, node.col)
                    for vn, vv in zip(node.var_names, vals):
                        env.define(vn, vv)
                else:
                    env.define(node.var_name, item)
                try:
                    self.exec_block(node.body, env)
                except ContinueSignal:
                    continue
                except BreakSignal:
                    break
            return None
        if isinstance(node, ast.AsyncFuncDef):
            fn_obj = SutraAsyncFunction(node, env, self)
            for dec in reversed(getattr(node, "decorators", [])):
                fn_obj = self.eval_expr(dec, env)(fn_obj)
            return env.define(node.name, fn_obj)
        if isinstance(node, ast.FuncDef):
            fn_obj = SutraFunction(node, env, self)
            for dec in reversed(getattr(node, "decorators", [])):
                fn_obj = self.eval_expr(dec, env)(fn_obj)
            return env.define(node.name, fn_obj)
        if isinstance(node, ast.ClassDef):
            parent_cls = None
            if node.parent is not None:
                parent_cls = env.get(node.parent, node.line, node.col)
                if not isinstance(parent_cls, SutraClass):
                    raise RuntimeErrorSutra(f"Parent '{node.parent}' is not a kaksha (class)", node.line, node.col)
            methods = {m.name: SutraFunction(m, env, self) for m in node.methods}
            cls_obj = SutraClass(node.name, methods, parent=parent_cls)
            for fn in methods.values():
                pass
            return env.define(node.name, cls_obj)
        if isinstance(node, ast.ReturnStmt):
            raise ReturnSignal(self.eval_expr(node.value, env) if node.value is not None else None)
        if isinstance(node, ast.PassStmt):
            return None
        if isinstance(node, ast.AssertStmt):
            if not self.eval_expr(node.condition, env):
                msg = self.eval_expr(node.message, env) if node.message is not None else "Assertion failed (maango)"
                raise RuntimeErrorSutra(str(msg), node.line, node.col)
            return None
        if isinstance(node, ast.DelStmt):
            t = node.target
            if isinstance(t, ast.Identifier):
                cur = env
                while cur is not None:
                    if t.name in cur.vars:
                        del cur.vars[t.name]
                        return None
                    cur = cur.parent
                raise RuntimeErrorSutra(f"Undefined variable '{t.name}'", node.line, node.col)
            if isinstance(t, ast.IndexExpr):
                obj = self.eval_expr(t.obj, env)
                idx = self.eval_expr(t.index, env)
                del obj[idx]
                return None
            raise RuntimeErrorSutra("Invalid target for 'mitao'", node.line, node.col)
        if isinstance(node, ast.GlobalStmt):
            for nm in node.names:
                if nm not in self.global_env.vars:
                    self.global_env.define(nm, None)
                env.vars.pop(nm, None)
            return None
        if isinstance(node, ast.BreakStmt):
            raise BreakSignal()
        if isinstance(node, ast.ContinueStmt):
            raise ContinueSignal()
        if isinstance(node, ast.TryCatchStmt):
            try:
                try:
                    return self.exec_block(node.try_body, env)
                except (ReturnSignal, BreakSignal, ContinueSignal):
                    raise
                except Exception as exc:
                    if node.catch_body:
                        if node.err_name:
                            env.define(node.err_name, str(exc))
                        return self.exec_block(node.catch_body, env)
                    raise
            finally:
                if getattr(node, "finally_body", None):
                    self.exec_block(node.finally_body, env)
        if isinstance(node, ast.ImportStmt):
            return self._exec_import(node, env)
        if isinstance(node, ast.ExprStmt):
            return self.eval_expr(node.expr, env)
        raise RuntimeErrorSutra(f"Unknown statement: {type(node).__name__}", node.line, node.col)

    def _exec_import(self, node: ast.ImportStmt, env: Environment) -> Any:
        mod_name = node.module_name
        _PY_STDLIB_DIRECT = {
            "collections", "itertools", "functools", "pathlib", "logging",
            "math", "datetime", "json", "re", "random", "statistics", "os", "sys",
        }
        if mod_name in _PY_STDLIB_DIRECT:
            import importlib as _importlib
            return env.define(node.alias or mod_name, _importlib.import_module(mod_name))
        if mod_name.startswith("py:"):
            import importlib as _importlib
            py_mod_name = mod_name[3:]
            try:
                py_mod = _importlib.import_module(py_mod_name)
            except Exception as e:
                raise RuntimeErrorSutra(f"Python module '{py_mod_name}' load nahi ho saka: {e}", node.line, node.col) from e
            alias = node.alias or py_mod_name.split(".")[-1]
            return env.define(alias, py_mod)
        builtin = self._get_builtin_module(mod_name)
        if builtin is not None:
            return env.define(node.alias or mod_name, builtin)
        candidate = mod_name if os.path.isabs(mod_name) else os.path.join(self.base_dir, mod_name)
        if not os.path.exists(candidate) and not candidate.endswith(".sutra"):
            candidate += ".sutra"
        if not os.path.exists(candidate):
            raise RuntimeErrorSutra(f"Module '{mod_name}' not found", node.line, node.col)
        abs_path = os.path.abspath(candidate)
        if abs_path in self._loading_modules:
            raise RuntimeErrorSutra(f"Circular import detected for '{mod_name}'", node.line, node.col)
        if abs_path not in self._loaded_modules:
            self._loading_modules.add(abs_path)
            try:
                with open(abs_path, "r", encoding="utf-8") as f:
                    src = f.read()
                mi = Interpreter(base_dir=os.path.dirname(abs_path))
                mi._loading_modules = self._loading_modules
                mi._loaded_modules = self._loaded_modules
                mi.run(src, filename=abs_path)
                exports = {k: v for k, v in mi.global_env.vars.items() if k not in self.global_env.vars or mi.global_env.vars[k] is not self.global_env.vars.get(k)}
                self._loaded_modules[abs_path] = ModuleNamespace(os.path.basename(abs_path), exports)
            finally:
                self._loading_modules.discard(abs_path)
        mod_ns = self._loaded_modules[abs_path]
        if node.alias:
            return env.define(node.alias, mod_ns)
        for k, v in mod_ns.__dict__.items():
            if not k.startswith("_"):
                env.define(k, v)
        return mod_ns

    def _exec_assign(self, target: ast.Node, op: str, val: Any, env: Environment, line: int, col: int) -> Any:
        if isinstance(target, ast.Identifier):
            if op != "=":
                val = self._apply_compound(env.get(target.name, line, col), op, val)
            return env.assign(target.name, val)
        if isinstance(target, ast.IndexExpr):
            obj, idx = self.eval_expr(target.obj, env), self.eval_expr(target.index, env)
            try:
                if op != "=":
                    val = self._apply_compound(obj[idx], op, val)
                obj[idx] = val
            except Exception as e:
                raise RuntimeErrorSutra(str(e), line, col) from e
            return val
        if isinstance(target, ast.MemberExpr):
            obj = self.eval_expr(target.obj, env)
            try:
                if op != "=":
                    val = self._apply_compound(getattr(obj, target.member), op, val)
                setattr(obj, target.member, val)
            except Exception as e:
                raise RuntimeErrorSutra(str(e), line, col) from e
            return val
        raise RuntimeErrorSutra("Invalid assignment target", line, col)

    def _apply_compound(self, cur: Any, op: str, val: Any) -> Any:
        if op == "+=": return cur + val
        if op == "-=": return cur - val
        if op == "*=": return cur * val
        if op == "/=": return cur / val
        raise RuntimeErrorSutra(f"Unsupported compound operator '{op}'")

    def eval_expr(self, node: ast.Node, env: Environment) -> Any:
        if isinstance(node, ast.NumberLit):
            return node.value
        if isinstance(node, ast.StringLit):
            return node.value
        if isinstance(node, ast.BoolLit):
            return node.value
        if isinstance(node, ast.NoneLit):
            return None
        if isinstance(node, ast.FStringLit):
            import re as _re
            def _repl(m):
                try:
                    val = self.eval_expr(Parser(Lexer(m.group(1)).tokenize()).parse_expression(), env)
                    return self._format_val(val)
                except Exception as exc:
                    raise RuntimeErrorSutra(f"Invalid f-string expression '{{{m.group(1)}}}': {exc}", node.line, node.col) from exc
            return _re.sub(r"\{([^}]+)\}", _repl, node.template)
        if isinstance(node, ast.TernaryExpr):
            return self.eval_expr(node.true_expr, env) if self.eval_expr(node.condition, env) else self.eval_expr(node.false_expr, env)
        if isinstance(node, ast.LambdaExpr):
            return SutraLambda(node, env, self)
        if isinstance(node, ast.ListComp):
            out_lst = []
            comp_env = Environment(parent=env)
            for item in self.eval_expr(node.iterable, env):
                comp_env.define(node.var_name, item)
                if node.condition is None or self.eval_expr(node.condition, comp_env):
                    out_lst.append(self.eval_expr(node.expr, comp_env))
            return out_lst
        if isinstance(node, ast.DictComp):
            out_dict = {}
            comp_env = Environment(parent=env)
            for item in self.eval_expr(node.iterable, env):
                comp_env.define(node.var_name, item)
                if node.condition is None or self.eval_expr(node.condition, comp_env):
                    out_dict[self.eval_expr(node.key_expr, comp_env)] = self.eval_expr(node.val_expr, comp_env)
            return out_dict
        if isinstance(node, ast.ListLit):
            return [self.eval_expr(e, env) for e in node.elements]
        if isinstance(node, ast.DictLit):
            try:
                return {self.eval_expr(k, env): self.eval_expr(v, env) for k, v in node.pairs}
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        if isinstance(node, ast.Identifier):
            return env.get(node.name, node.line, node.col)
        if isinstance(node, ast.UnaryOp):
            v = self.eval_expr(node.operand, env)
            return -v if node.op == "-" else (+v if node.op == "+" else not v)
        if isinstance(node, ast.BinaryOp):
            if node.op == "and":
                return self.eval_expr(node.left, env) and self.eval_expr(node.right, env)
            if node.op == "or":
                return self.eval_expr(node.left, env) or self.eval_expr(node.right, env)
            l, r = self.eval_expr(node.left, env), self.eval_expr(node.right, env)
            ops: Dict[str, Callable[[Any, Any], Any]] = {
                "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
                "/": lambda a, b: a / b, "%": lambda a, b: a % b, "**": lambda a, b: a ** b,
                "@": lambda a, b: a @ b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
                "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
                "in": lambda a, b: a in b, "not in": lambda a, b: a not in b,
            }
            try:
                return ops[node.op](l, r)
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        if isinstance(node, ast.MemberExpr):
            obj = self.eval_expr(node.obj, env)
            if isinstance(obj, dict) and node.member in obj:
                return obj[node.member]
            if hasattr(obj, node.member):
                return getattr(obj, node.member)
            raise RuntimeErrorSutra(f"'{type(obj).__name__}' has no attribute '{node.member}'", node.line, node.col)
        if isinstance(node, ast.ChainedComparison):
            cmp_map = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "in": lambda a, b: a in b, "not in": lambda a, b: a not in b}
            try:
                left = self.eval_expr(node.operands[0], env)
                for i, op in enumerate(node.ops):
                    right = self.eval_expr(node.operands[i + 1], env)
                    if not cmp_map[op](left, right):
                        return False
                    left = right
                return True
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        if isinstance(node, ast.SliceExpr):
            obj = self.eval_expr(node.obj, env)
            st = self.eval_expr(node.start, env) if node.start is not None else None
            sp = self.eval_expr(node.stop, env) if node.stop is not None else None
            stp = self.eval_expr(node.step, env) if node.step is not None else None
            try:
                return obj[slice(st, sp, stp)]
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        if isinstance(node, ast.IndexExpr):
            try:
                return self.eval_expr(node.obj, env)[self.eval_expr(node.index, env)]
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        if isinstance(node, ast.CallExpr):
            callee = self.eval_expr(node.callee, env)
            if not callable(callee):
                raise RuntimeErrorSutra(f"'{type(callee).__name__}' is not callable", node.line, node.col)
            args = []
            kwargs = {}
            for a in node.args:
                if isinstance(a, ast.StarArg):
                    args.extend(list(self.eval_expr(a.expr, env)))
                elif isinstance(a, ast.KwStarArg):
                    kwargs.update(dict(self.eval_expr(a.expr, env)))
                else:
                    args.append(self.eval_expr(a, env))
            for k, v in node.kwargs:
                kwargs[k] = self.eval_expr(v, env)
            try:
                return callee(*args, **kwargs)
            except (RuntimeErrorSutra, ReturnSignal, BreakSignal, ContinueSignal):
                raise
            except Exception as e:
                raise RuntimeErrorSutra(str(e), node.line, node.col) from e
        raise RuntimeErrorSutra(f"Unknown expression: {type(node).__name__}", node.line, node.col)

    def _format_val(self, val: Any) -> str:
        if val is True:
            return "sahi"
        if val is False:
            return "galat"
        if val is None:
            return "khali"
        return str(val)
