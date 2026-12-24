"""core.whats_new: read the latest commits of the repository holding the app, for the app's
"What's new" panel.

recent_commits() runs ``git log`` with a timeout, validates every line it prints and returns
the commits newest first with their dates in local time. Every failure (git missing, timeout,
non-zero exit, undecodable or malformed output) raises WhatsNewError naming the function, the
repository path and the exact cause, so the app can show it instead of a blank panel.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime

FIELD_SEP = "\x1f"
GIT_FORMAT = f"%cI{FIELD_SEP}%s"


class WhatsNewError(RuntimeError):
    """git could not be read, or printed something this module does not accept."""


@dataclass(frozen=True)
class Commit:
    when: datetime   # local time, timezone-aware
    subject: str

    def label(self) -> str:
        return f"{self.when:%Y-%m-%d %H:%M}  {self.subject}"


def _fail(repo_dir: str, cause: str) -> WhatsNewError:
    return WhatsNewError(f"whats_new.recent_commits(repo_dir={repo_dir!r}): {cause}")


def parse_log(text: str, repo_dir: str = "?") -> list[Commit]:
    """Parse ``git log --format=%cI<US>%s`` output. Raises WhatsNewError on any malformed line."""
    commits: list[Commit] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(FIELD_SEP)
        if len(parts) != 2:
            raise _fail(repo_dir, f"malformed git log line {n}: expected 2 fields, got "
                                  f"{len(parts)}: {line[:120]!r}")
        stamp, subject = parts[0].strip(), parts[1].strip()
        try:
            when = datetime.fromisoformat(stamp)
        except ValueError:
            raise _fail(repo_dir, f"malformed git log line {n}: bad timestamp {stamp!r}") from None
        if when.tzinfo is None:
            raise _fail(repo_dir, f"malformed git log line {n}: timestamp {stamp!r} has no timezone")
        if not subject:
            raise _fail(repo_dir, f"malformed git log line {n}: empty subject")
        commits.append(Commit(when=when.astimezone(), subject=subject))
    return commits


def recent_commits(repo_dir: str, limit: int = 10, timeout: float = 5.0) -> list[Commit]:
    """Return up to ``limit`` commits of the checked-out branch, newest first (git log order)."""
    if not isinstance(limit, int) or limit < 1:
        raise _fail(repo_dir, f"limit must be a positive integer, got {limit!r}")
    cmd = ["git", "log", f"-{limit}", f"--format={GIT_FORMAT}", "--no-color"]
    try:
        proc = subprocess.run(cmd, cwd=repo_dir, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        # Raised both when the git executable is missing and when repo_dir does not exist.
        raise _fail(repo_dir, f"git is not installed or not on PATH, or the folder is missing ({exc})") from exc
    except subprocess.TimeoutExpired:
        raise _fail(repo_dir, f"git log timed out after {timeout:g}s") from None
    except OSError as exc:
        raise _fail(repo_dir, f"could not run git: {exc}") from exc
    try:
        out = proc.stdout.decode("utf-8")
        err = proc.stderr.decode("utf-8", errors="replace").strip()
    except UnicodeDecodeError as exc:
        raise _fail(repo_dir, f"git log printed non-UTF-8 output ({exc})") from exc
    if proc.returncode != 0:
        if "does not have any commits" in err:
            raise _fail(repo_dir, "the branch has no commits yet")
        raise _fail(repo_dir, f"git log exited {proc.returncode}: {err or '(no message)'}")
    commits = parse_log(out, repo_dir)
    if not commits:
        raise _fail(repo_dir, "git log returned no commits")
    return commits
