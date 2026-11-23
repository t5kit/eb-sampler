"""HumanEval helpers: loading problems, building prompts, and checking completions.

No torch dependency, so this module can be tested without a model.

WARNING: ``run_check`` executes model-generated code in a subprocess (with a timeout,
inside a temporary directory). It is not a real sandbox.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HUMANEVAL_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"

INSTRUCTION = (
    "Complete the following Python function. Return the full function in a code block.\n\n"
)


def load_problems(cache_dir: Path) -> list[dict]:
    """Download HumanEval once (164 problems) and return them in order."""
    path = Path(cache_dir) / "HumanEval.jsonl.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HUMANEVAL_URL, tmp)
        tmp.rename(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_user_message(problem: dict) -> str:
    return f"{INSTRUCTION}```python\n{problem['prompt']}```"


_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|$)", re.DOTALL)


def extract_code(text: str) -> str:
    """Take the first fenced code block; fall back to the raw text."""
    m = _FENCE.search(text)
    return (m.group(1) if m else text).rstrip() + "\n"


def build_program(problem: dict, completion_text: str) -> str:
    """Assemble prompt + model code + unit tests into one runnable script."""
    code = extract_code(completion_text)
    entry = problem["entry_point"]
    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, re.MULTILINE):
        # Full function from the model. Keep the original prompt first so its imports and
        # helper functions exist; the model's definition then replaces the stub.
        body = problem["prompt"] + "    pass\n\n" + code
    else:
        # Only the function body was produced.
        body = problem["prompt"] + code
    return f"{body}\n\n{problem['test']}\n\ncheck({entry})\n"


def run_check(program: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Run ``program`` in an isolated interpreter. Returns (passed, short error message)."""
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "prog.py"
        script.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if r.returncode == 0:
        return True, ""
    lines = r.stderr.strip().splitlines()
    return False, lines[-1][:200] if lines else f"exit code {r.returncode}"
