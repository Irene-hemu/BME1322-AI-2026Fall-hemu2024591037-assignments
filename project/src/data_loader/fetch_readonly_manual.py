"""Run from workspace root: python -m project.src.data_loader.fetch_readonly_manual."""
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from ..config import load_config


def _git(repo_path: Path, *args: str) -> str:
    approved = {
        ("rev-parse", "--show-toplevel"), ("rev-parse", "HEAD"),
        ("status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"),
        ("remote", "get-url", "--all", "origin"),
        ("remote", "get-url", "--push", "--all", "origin"),
        ("remote", "set-url", "--push", "origin", load_config().disabled_push_url),
    }
    if args not in approved:
        raise ValueError(f"Git operation not approved for read-only manual: {args}")
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(
        ["git", "-C", str(repo_path), *args], check=True, capture_output=True,
        text=True, encoding="utf-8", env=env,
    )
    return result.stdout


def assert_repo_untouched(repo_path: Path) -> dict:
    """Never repair a dirty repository. Inspect untracked files and submodules too."""
    repo_path = Path(repo_path).resolve()
    if not (repo_path / ".git").is_dir():
        raise RuntimeError(f"Missing independent manual clone: {repo_path}")
    if Path(_git(repo_path, "rev-parse", "--show-toplevel").strip()).resolve() != repo_path:
        raise RuntimeError("Manual path is not the repository root")
    status = _git(repo_path, "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none")
    if status:
        raise RuntimeError(f"Manual repository changed; do not repair automatically:\n{status}")
    config = load_config()
    fetch_urls = _git(repo_path, "remote", "get-url", "--all", "origin").splitlines()
    push_urls = _git(repo_path, "remote", "get-url", "--push", "--all", "origin").splitlines()
    if fetch_urls != [config.manual_repo_url]:
        raise RuntimeError(f"Unexpected manual origin: {fetch_urls}")
    if push_urls != [config.disabled_push_url]:
        raise RuntimeError(f"Manual push URL is not locked: {push_urls}")
    head = _git(repo_path, "rev-parse", "HEAD").strip()
    chapters = repo_path / config.manual_chapters_dir
    files = sorted(chapters.rglob("*.md"))
    if not files:
        raise RuntimeError("Manual chapters/*.md are missing")
    info = {"head": head, "markdown_files": len(files), "status": "", "push_url": push_urls[0]}
    print(f"READ_ONLY_OK head={head[:7]} chapter_md_files={len(files)} status=clean push={push_urls[0]}", flush=True)
    return info


def fetch_readonly_manual() -> Path:
    config = load_config()
    repo_path = config.manual_path
    if repo_path.is_symlink() or repo_path.resolve() != repo_path.absolute():
        raise RuntimeError("Manual cache path must not traverse a symlink or junction")
    if not repo_path.exists():
        if os.environ.get("BME_AUDIT_OFFLINE") == "1":
            raise RuntimeError("Offline mode: manual download disabled")
        repo_path.parent.mkdir(parents=True, exist_ok=True)
        # Push is disabled even during cloning; explicit required lock follows immediately.
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "clone", "--config",
             f"remote.origin.pushurl={config.disabled_push_url}", config.manual_repo_url, str(repo_path)],
            check=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        _git(repo_path, "remote", "set-url", "--push", "origin", config.disabled_push_url)
    if not (repo_path / ".git").is_dir():
        raise RuntimeError("Existing cache is not a clone; refusing to overwrite it")
    assert_repo_untouched(repo_path)
    return repo_path


def read_file_at_commit(repo_path: Path, commit_hash: str, rel_path: str) -> str:
    """Only git show: never materialize history in the external working tree."""
    if not re.fullmatch(r"(?:HEAD|[0-9a-fA-F]{7,40})(?:~1)?", commit_hash):
        raise ValueError("Use HEAD or a hexadecimal commit ID, optionally followed by ~1")
    path = PurePosixPath(rel_path)
    if (path.is_absolute() or ".." in path.parts or "\\" in rel_path
            or ":" in rel_path or not rel_path or rel_path.startswith("-")):
        raise ValueError("Expected a repository-relative POSIX path")
    result = subprocess.run(
        ["git", "-C", str(repo_path), "show", f"{commit_hash}:{rel_path}"],
        check=True, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )
    return result.stdout


if __name__ == "__main__":
    fetch_readonly_manual()
