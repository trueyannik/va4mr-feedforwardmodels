"""Record which code produced a result (written into ``run.json`` / ``eval.json``)."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# only code counts as "dirty": result files under results/ change during a run
CODE_PATHS = ("src", "scripts", "pyproject.toml")


def git_state(repo: str | Path = REPO_ROOT) -> dict:
    """``{"commit": <sha>, "dirty": <uncommitted code changes>}``; None values outside a git checkout."""

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None}
    status = git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    return {"commit": commit, "dirty": None if status is None else bool(status)}
