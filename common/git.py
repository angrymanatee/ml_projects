import subprocess
from pathlib import Path


def _run(args: list[str], repo: Path | None = None) -> str:
    output = subprocess.check_output(args, stderr=subprocess.DEVNULL, cwd=repo)
    return output.decode().strip()


def get_sha(short: bool = True, repo: Path | None = None) -> str:
    """Return the SHA of HEAD, appending '-dirty' if there are uncommitted changes.

    Returns 'unknown' when not inside a git repo (e.g. on a remote training pod).

    Args:
        short: If True, return the abbreviated (7-char) SHA.
        repo: Directory of the repo to read. Defaults to the working directory.
    """
    args = (
        ["git", "rev-parse", "--short", "HEAD"]
        if short
        else ["git", "rev-parse", "HEAD"]
    )
    try:
        sha = _run(args, repo)
    except subprocess.CalledProcessError, FileNotFoundError:
        return "unknown"
    return f"{sha}-dirty" if is_dirty(repo) else sha


def get_branch() -> str:
    """Return the current branch name, or the short SHA if in detached HEAD state.

    Returns 'unknown' when not inside a git repo (e.g. on a remote training pod).
    """
    try:
        return _run(["git", "symbolic-ref", "--short", "HEAD"])
    except subprocess.CalledProcessError:
        pass
    try:
        return get_sha(short=True)
    except subprocess.CalledProcessError:
        return "unknown"


def is_dirty(repo: Path | None = None) -> bool:
    """Return True if there are uncommitted changes (tracked or staged)."""
    result = subprocess.run(
        ["git", "diff", "--quiet", "HEAD"],
        stderr=subprocess.DEVNULL,
        cwd=repo,
    )
    return result.returncode != 0
