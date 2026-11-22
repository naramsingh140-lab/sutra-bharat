#!/usr/bin/env python3
"""Console script entrypoint (`sutra`) for C-Sutra v11.0.0."""

import os
import sys

__version__ = "11.0.0"


def run_file(path: str, turbo: bool = False) -> int:
    if not os.path.exists(path):
        print(f"Error: File '{path}' not found.", file=sys.stderr)
        return 1
    try:
        from .interpreter import Interpreter
        with open(path, "r", encoding="utf-8") as f:
            source = f.read()
        interp = Interpreter(base_dir=os.path.dirname(os.path.abspath(path)))
        if turbo:
            from .sutra_turbo import run_turbo
            try:
                run_turbo(source, interp.global_env.vars)
                return 0
            except Exception:
                pass
        interp.run(source, filename=path)
        return 0
    except Exception as e:
        print(f"Sutra Error [{path}]: {e}", file=sys.stderr)
        return 1


def run_py(path: str) -> int:
    if not os.path.exists(path):
        print(f"Error: File '{path}' not found.", file=sys.stderr)
        return 1
    from .sutra_turbo import SutraToPythonTranspiler
    with open(path, "r", encoding="utf-8") as f:
        print(SutraToPythonTranspiler().transpile(f.read()))
    return 0


def run_code(code: str) -> int:
    try:
        from .interpreter import Interpreter
        interp = Interpreter()
        interp.run(code, filename="<cli>")
        return 0
    except Exception as e:
        print(f"Sutra Error: {e}", file=sys.stderr)
        return 1


def run_check(path: str) -> int:
    if not os.path.exists(path):
        print(f"Error: File '{path}' not found.", file=sys.stderr)
        return 1
    from .sutra_linter import check_sutra_source
    with open(path, "r", encoding="utf-8") as f:
        res = check_sutra_source(f.read())
    for w in res["warnings"]:
        print(f"[WARNING] {w}")
    for err in res["errors"]:
        print(f"[ERROR] {err}", file=sys.stderr)
    if res["errors"]:
        return 1
    print(f"OK: '{path}' mein koi syntax ya undefined-variable error nahi mila.")
    return 0


def run_build(path: str, out_bin: str = "") -> int:
    if not os.path.exists(path):
        print(f"Error: File '{path}' not found.", file=sys.stderr)
        return 1
    if not out_bin:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_bin = stem + (".exe" if os.name == "nt" else "")
    from .c_sutra_compiler import compile_to_native_binary
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    try:
        built = compile_to_native_binary(src, out_bin)
        print(f"C-Sutra Native Binary Ready: {built}")
        return 0
    except Exception as e:
        print(f"C-Sutra Build Error: {e}", file=sys.stderr)
        return 1


def run_repl() -> int:
    from .interpreter import Interpreter
    print(f"Namaste! C-Sutra v{__version__} REPL ('exit' likhkar bahar niklein)")
    interp = Interpreter()
    while True:
        try:
            line = input("sutra> ")
        except (EOFError, KeyboardInterrupt):
            print("\nNamaste!")
            break
        if line.strip() in ("exit", "quit", "bye"):
            break
        if not line.strip():
            continue
        try:
            res = interp.run(line)
            if res is not None:
                print(interp._format_val(res))
        except Exception as e:
            print(f"Error: {e}")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(f"C-Sutra v{__version__} — Unified Sutra + C + Turbo Indian AI-First Language")
        print("Usage:")
        print("  sutra <file.sutra>              Run a Sutra script")
        print("  sutra turbo <file.sutra>        Run via Turbo Python Bytecode mode")
        print("  sutra py <file.sutra>           Inspect transpiled Python code")
        print("  sutra build <file.sutra> [-o]   Compile .sutra -> C11 -> standalone native binary")
        print("  sutra check <file.sutra>        Static error & lint check")
        print("  sutra -c \"<code>\"               Execute inline Sutra code")
        print("  sutra repl                      Start interactive REPL")
        print("  sutra --version                 Show version")
        return 0
    cmd = sys.argv[1]
    if cmd in ("-v", "--version", "version"):
        print(f"C-Sutra v{__version__}")
        return 0
    if cmd in ("-h", "--help", "help"):
        sys.argv = [sys.argv[0]]
        return main()
    if cmd == "-c" and len(sys.argv) >= 3:
        return run_code(sys.argv[2])
    if cmd == "check" and len(sys.argv) >= 3:
        return run_check(sys.argv[2])
    if cmd == "py" and len(sys.argv) >= 3:
        return run_py(sys.argv[2])
    if cmd == "turbo" and len(sys.argv) >= 3:
        return run_file(sys.argv[2], turbo=True)
    if cmd == "build" and len(sys.argv) >= 3:
        out_bin = sys.argv[4] if len(sys.argv) >= 5 and sys.argv[3] == "-o" else ""
        return run_build(sys.argv[2], out_bin)
    if cmd == "run" and len(sys.argv) >= 3:
        return run_file(sys.argv[2])
    if cmd == "repl":
        return run_repl()
    if cmd.endswith(".sutra"):
        return run_file(cmd)
    print(f"Unknown command: {cmd}")
    return 1
