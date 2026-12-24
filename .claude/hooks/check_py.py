"""PostToolUse hook: fail loudly after Claude edits a Python file.

Compiles the edited file, then runs its matching tests (tests/test_<stem>.py
in the same project root). On any failure, prints the full error to stderr
and exits 2, which Claude Code feeds back to Claude so it can repair it.
Hook errors themselves (bad payload, pytest missing) also exit 2, never pass silently.
"""
import json
import py_compile
import subprocess
import sys
from pathlib import Path

MAX_OUT = 6000


def fail(msg: str) -> None:
    sys.stderr.write(f"[check_py hook] {msg}\n")
    sys.exit(2)


def main() -> None:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        fail(f"could not parse hook stdin as JSON ({exc}); first 200 chars: {raw[:200]!r}")
    tool_input = payload.get("tool_input") or {}
    path_str = tool_input.get("file_path") or (payload.get("tool_response") or {}).get("filePath")
    if not path_str:
        fail(f"no file_path in payload for tool {payload.get('tool_name')!r}")
    path = Path(path_str)
    if path.suffix != ".py" or ".bak" in path.name:
        return
    if not path.exists():
        fail(f"edited file does not exist: {path}")

    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        if "--tests-only" in sys.argv:
            return  # the compile-only hook already reported it
        fail(f"SYNTAX ERROR in {path}:\n{exc.msg}")

    if "--compile-only" in sys.argv:
        return

    # Find project root: nearest parent holding pytest.ini.
    root = next((p for p in path.parents if (p / "pytest.ini").exists()), None)
    if root is None:
        return  # not inside a pytest project; compile check was enough
    if path.name.startswith("test_"):
        test_file = path
    else:
        test_file = root / "tests" / f"test_{path.stem}.py"
    if not test_file.exists():
        return

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", "-q", "--no-header", str(test_file)],
            cwd=root, capture_output=True, text=True, timeout=900,
        )
    except subprocess.TimeoutExpired:
        fail(f"TIMEOUT: {test_file.name} took over 900s after editing {path.name}")
    except OSError as exc:
        fail(f"could not launch pytest for {test_file}: {exc}")
    if proc.returncode != 0:
        out = (proc.stdout + proc.stderr).strip()
        if len(out) > MAX_OUT:
            out = "...(truncated)...\n" + out[-MAX_OUT:]
        fail(f"TESTS FAILED: {test_file.relative_to(root)} (exit {proc.returncode}) "
             f"after editing {path.name}. Fix before continuing.\n{out}")


if __name__ == "__main__":
    main()
