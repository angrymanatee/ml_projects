import subprocess
from pathlib import Path

from common.git import get_sha


def git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    return subprocess.check_output(["git", *identity, *args], cwd=repo, text=True)


def make_repo(repo: Path) -> str:
    git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("a")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "--no-verify", "-m", "first")
    return git(repo, "rev-parse", "--short", "HEAD").strip()


def test_get_sha_reads_the_given_repo(tmp_path: Path) -> None:
    assert get_sha(repo=tmp_path) == "unknown"
    assert get_sha(repo=tmp_path / "missing") == "unknown"
    sha = make_repo(tmp_path)
    assert get_sha(repo=tmp_path) == sha


def test_get_sha_marks_the_given_repo_dirty(tmp_path: Path) -> None:
    sha = make_repo(tmp_path)
    (tmp_path / "tracked.txt").write_text("b")
    assert get_sha(repo=tmp_path) == f"{sha}-dirty"
