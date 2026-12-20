"""Isolated GitHub Pages publisher with proxy fallback, lockfile, throttle, and dry-run support."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Optional, Sequence, TextIO, Union

logger = logging.getLogger("tapelock.publish")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "TapeLock"
    / "gh_pages_repo"
)
DEFAULT_LOCK_DIR = Path(r"D:\Orca\tapelock\data")
DEFAULT_REMOTE_URL = os.environ.get(
    "TAPELOCK_PAGES_REMOTE_URL",
    "https://github.com/Wilson1030/TapeLock.git",
)
DEFAULT_BRANCH = "gh-pages"
DEFAULT_MIN_INTERVAL_SEC = 60.0
DEFAULT_LOCK_TIMEOUT_SEC = 5.0
DEFAULT_AUTHOR_NAME = "Ethereal"
DEFAULT_AUTHOR_EMAIL = "144706512+Wilson1030@users.noreply.github.com"

GitRunner = Callable[[Path, Sequence[str], int], subprocess.CompletedProcess]


def _default_git_runner(repo_dir: Path, args: Sequence[str], timeout: int = 45) -> subprocess.CompletedProcess:
    """Run git inside the isolated GitHub Pages directory."""
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _git_push_with_proxy_fallback(
    repo_dir: Path,
    push_args: Sequence[str],
    *,
    timeout: int = 60,
    git_runner: GitRunner = _default_git_runner,
) -> subprocess.CompletedProcess:
    """Run a remote Git command with direct fallback for proxy errors."""  # CHANGED
    res = git_runner(repo_dir, list(push_args), timeout)
    if res.returncode == 0:
        return res
    err_txt = f"{res.stderr or ''}\n{res.stdout or ''}".lower()
    if "proxy" not in err_txt:
        return res
    logger.info("Retrying git %s directly (bypassing unreachable local proxy)", push_args[0])
    return git_runner(repo_dir, ["-c", "http.proxy=", "-c", "https.proxy=", *push_args], timeout)


def _validate_target_repo(repo_dir: Path) -> Path:
    resolved = Path(repo_dir).resolve()
    root = REPO_ROOT.resolve()
    if resolved == root or resolved.is_relative_to(root):
        raise ValueError(f"Refusing to initialize GitHub Pages repo inside TapeLock worktree: {resolved}")
    return resolved


def _git_checked(repo_dir: Path, args: Sequence[str], label: str, *, git_runner: GitRunner) -> None:
    res = git_runner(repo_dir, list(args), 45)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed: {res.stderr.strip() or res.stdout.strip()}")


def _fetch_remote_branch(repo_dir: Path, branch: str, *, git_runner: GitRunner) -> bool:  # CHANGED
    """Fetch remote `branch` into `refs/remotes/origin/<branch>` even for single-branch clones."""
    remote_ref = f"refs/heads/{branch}"
    refspec = f"+{remote_ref}:refs/remotes/origin/{branch}"
    fetch = _git_push_with_proxy_fallback(repo_dir, ["fetch", "origin", refspec], timeout=30, git_runner=git_runner)
    if fetch.returncode == 0:
        # Only report success when the tracking ref really exists; a fetch that silently
        # skips an unborn/empty remote branch must not send the caller into `checkout -B`.
        tracking = git_runner(
            repo_dir, ["rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{branch}"], 45,
        )
        return tracking.returncode == 0
    lookup = _git_push_with_proxy_fallback(
        repo_dir, ["ls-remote", "--exit-code", "origin", remote_ref], timeout=30, git_runner=git_runner,
    )
    if lookup.returncode == 2:
        return False  # empty/fresh remote or the branch simply does not exist yet
    if lookup.returncode == 0 and not lookup.stdout.strip():
        return False
    raise RuntimeError(f"git fetch {branch} failed: {fetch.stderr.strip() or fetch.stdout.strip()}")


def _is_unborn_head(repo_dir: Path, *, git_runner: GitRunner) -> bool:
    """True when HEAD points at a branch with no commits yet (fresh init / clone of empty remote)."""
    return git_runner(repo_dir, ["rev-parse", "--verify", "--quiet", "HEAD"], 45).returncode != 0


def _local_branch_exists(repo_dir: Path, branch: str, *, git_runner: GitRunner) -> bool:
    return git_runner(
        repo_dir, ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], 45,
    ).returncode == 0


def _repoint_unborn_head(repo_dir: Path, branch: str, *, git_runner: GitRunner) -> bool:
    """Move an unborn HEAD (fresh init / clone of empty remote) onto the deploy branch."""
    if git_runner(repo_dir, ["checkout", "-B", branch], 45).returncode == 0:
        return True
    return git_runner(repo_dir, ["symbolic-ref", "HEAD", f"refs/heads/{branch}"], 45).returncode == 0


def _create_orphan_branch(repo_dir: Path, branch: str, *, git_runner: GitRunner) -> None:
    """Start a brand-new orphan deploy branch (no inherited files) from existing history."""
    orphan = git_runner(repo_dir, ["checkout", "--orphan", branch], 45)
    if orphan.returncode != 0:
        raise RuntimeError(f"git checkout --orphan {branch} failed: {orphan.stderr.strip() or orphan.stdout.strip()}")
    git_runner(repo_dir, ["reset"], 45)


def _ensure_branch_checked_out(repo_dir: Path, branch: str, *, git_runner: GitRunner) -> None:
    """Switch an existing Pages repo checkout onto `branch` (e.g. migrating main -> gh-pages)."""
    cur = git_runner(repo_dir, ["symbolic-ref", "--short", "HEAD"], 45)
    on_branch = cur.returncode == 0 and cur.stdout.strip() == branch  # CHANGED
    if _local_branch_exists(repo_dir, branch, git_runner=git_runner):
        if not on_branch:  # CHANGED
            _git_checked(repo_dir, ["checkout", "-f", branch], f"git checkout {branch}", git_runner=git_runner)
        return
    if _fetch_remote_branch(repo_dir, branch, git_runner=git_runner):  # CHANGED
        _git_checked(  # CHANGED
            repo_dir, ["checkout", "-f", "-B", branch, f"refs/remotes/origin/{branch}"],
            f"git checkout -B {branch}", git_runner=git_runner,
        )
        return
    if on_branch:  # CHANGED
        return
    # Fresh/empty repo: repoint the unborn HEAD instead of forcing an unnecessary --orphan.
    if _is_unborn_head(repo_dir, git_runner=git_runner) and _repoint_unborn_head(
        repo_dir, branch, git_runner=git_runner
    ):
        return
    _create_orphan_branch(repo_dir, branch, git_runner=git_runner)


def _ensure_repo_initialized(
    repo_dir: Path,
    remote_url: str,
    branch: str,
    author_name: str,
    author_email: str,
    *,
    git_runner: GitRunner,
) -> None:
    """Initialize an isolated git repo outside the TapeLock source worktree."""
    _validate_target_repo(repo_dir)

    repo_dir.mkdir(parents=True, exist_ok=True)
    is_existing = (repo_dir / ".git").exists()
    if not is_existing:
        res = git_runner(repo_dir, ["init", "-b", branch], 45)
        if res.returncode != 0:
            res2 = git_runner(repo_dir, ["init"], 45)
            if res2.returncode != 0:
                raise RuntimeError(f"git init failed: {res2.stderr.strip() or res2.stdout.strip()}")
            git_runner(repo_dir, ["checkout", "-B", branch], 45)

    git_runner(repo_dir, ["config", "user.name", author_name], 45)
    git_runner(repo_dir, ["config", "user.email", author_email], 45)

    rem_get = git_runner(repo_dir, ["remote", "get-url", "origin"], 45)
    if rem_get.returncode != 0:
        rem_add = git_runner(repo_dir, ["remote", "add", "origin", remote_url], 45)
        if rem_add.returncode != 0:
            raise RuntimeError(f"git remote add failed: {rem_add.stderr.strip()}")
    elif rem_get.stdout.strip() != remote_url:
        git_runner(repo_dir, ["remote", "set-url", "origin", remote_url], 45)

    _ensure_branch_checked_out(repo_dir, branch, git_runner=git_runner)  # CHANGED


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via temp file + os.replace with brief Windows PermissionError retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
        for attempt in range(5):
            try:
                os.replace(str(tmp_path), str(path))
                tmp_path = None
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _lock_fd(lock_file: TextIO) -> None:
    lock_file.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(lock_file: TextIO) -> None:
    lock_file.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _acquire_publish_lock(lock_path: Path, timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SEC) -> Optional[TextIO]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    while True:
        fh = open(lock_path, "a+", encoding="utf-8")
        try:
            _lock_fd(fh)
            fh.seek(0)
            fh.truncate(0)
            fh.write(f"{os.getpid()}\n")
            fh.flush()
            return fh
        except OSError:
            fh.close()
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.1)


def _release_publish_lock(lock_file: Optional[TextIO]) -> None:
    if lock_file is None:
        return
    try:
        _unlock_fd(lock_file)
    except OSError:
        pass
    finally:
        try:
            lock_file.close()
        except OSError:
            pass


def _resolve_min_interval_sec(min_interval_sec: Optional[float]) -> float:
    if min_interval_sec is not None:
        return max(0.0, float(min_interval_sec))
    env_raw = os.environ.get("TAPELOCK_PUBLISH_MIN_INTERVAL_SEC", "").strip()
    if env_raw:
        try:
            return max(0.0, float(env_raw))
        except ValueError:
            logger.warning("Invalid TAPELOCK_PUBLISH_MIN_INTERVAL_SEC=%r; using default", env_raw)
    return DEFAULT_MIN_INTERVAL_SEC


def _read_generated_at_for_html(src: Path, src_bytes: bytes, sha: str) -> str:  # CHANGED
    head_chunk = src_bytes[:65536].decode("utf-8", errors="ignore")
    for pattern in (
        r'<meta\s+name="tapelock-generated-at"\s+content="([^"]+)"',
        r'id="sync-ts"[^>]*>[^·<]*·\s*([^<]+)<',
        r'"generated_at"\s*:\s*"([^"]+)"',
    ):
        if m := re.search(pattern, head_chunk):
            return m.group(1).strip()
    sibling_version = src.parent / "version.json"
    if sibling_version.exists():
        try:
            data = json.loads(sibling_version.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("sha256") == sha and data.get("generated_at"):  # CHANGED
                return str(data["generated_at"])
        except Exception:
            pass
    return ""


def _check_throttle(
    ts_marker_path: Path, eff_min_interval: float, has_head: bool, force: bool, now_ts: float, sha: str
) -> Optional[Dict[str, Any]]:
    if force or eff_min_interval <= 0 or not has_head or not ts_marker_path.exists():
        return None
    try:
        elapsed = now_ts - float(ts_marker_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None
    if 0.0 <= elapsed < eff_min_interval:
        return {
            "ok": True,
            "skipped": True,
            "reason": "throttled",
            "sha256": sha,
            "elapsed_sec": round(elapsed, 2),
            "min_interval_sec": eff_min_interval,
        }
    return None


def _is_unchanged_commit(
    target_repo: Path, new_sha: str, has_head: bool, git_runner: GitRunner
) -> bool:
    if not has_head:
        return False
    index_path = target_repo / "index.html"
    version_path = target_repo / "version.json"
    nojekyll_path = target_repo / ".nojekyll"
    marker_path = target_repo / ".git" / "tapelock_last_pushed_sha256"
    if not (index_path.exists() and version_path.exists() and nojekyll_path.exists() and marker_path.exists()):
        return False
    if hashlib.sha256(index_path.read_bytes()).hexdigest() != new_sha:
        return False
    if marker_path.read_text(encoding="utf-8").strip() != new_sha:
        return False
    nojekyll_tracked = git_runner(target_repo, ["ls-files", "--error-unmatch", ".nojekyll"], 45).returncode == 0
    version_tracked = git_runner(target_repo, ["ls-files", "--error-unmatch", "version.json"], 45).returncode == 0
    return nojekyll_tracked and version_tracked


def _amend_and_push_existing(target_repo: Path, branch: str, git_runner: GitRunner) -> subprocess.CompletedProcess:
    if git_runner(target_repo, ["diff", "--cached", "--quiet"], 45).returncode != 0:
        amend = git_runner(target_repo, ["commit", "--amend", "--no-edit", "--reset-author"], 45)
        if amend.returncode != 0:
            raise RuntimeError(f"git commit --amend failed: {amend.stderr.strip() or amend.stdout.strip()}")
    if _fetch_remote_branch(target_repo, branch, git_runner=git_runner):  # CHANGED
        # Git resolves an implicit lease using the remote's configured fetch mappings.  # CHANGED
        fetch_config = git_runner(target_repo, ["config", "--get-all", "remote.origin.fetch"], 45)  # CHANGED
        mappings = {line.lstrip("+") for line in fetch_config.stdout.splitlines()}  # CHANGED
        branch_mapping = f"refs/heads/{branch}:refs/remotes/origin/{branch}"  # CHANGED
        if branch_mapping not in mappings and "refs/heads/*:refs/remotes/origin/*" not in mappings:  # CHANGED
            _git_checked(  # CHANGED
                target_repo, ["remote", "set-branches", "--add", "origin", branch],
                "git remote set-branches", git_runner=git_runner,
            )
        args = ["push", "--force-with-lease", "origin", branch]  # CHANGED
    else:  # CHANGED
        args = ["push", "-u", "origin", branch]  # CHANGED
    return _git_push_with_proxy_fallback(target_repo, args, git_runner=git_runner)


def _is_push_rejection(push: subprocess.CompletedProcess) -> bool:
    """True when the remote rejected the push because its branch already has other history."""
    err_txt = f"{push.stderr or ''}\n{push.stdout or ''}".lower()
    return any(tok in err_txt for tok in ("non-fast-forward", "fetch first", "updates were rejected"))


def _commit_and_push_pages(
    target_repo: Path,
    branch: str,
    has_head: bool,
    author_name: str,
    author_email: str,
    git_runner: GitRunner,
) -> None:
    add_res = git_runner(target_repo, ["add", "-A", "index.html", "version.json", ".nojekyll"], 45)
    if add_res.returncode != 0:
        raise RuntimeError(f"git add failed: {add_res.stderr.strip()}")
    if not has_head:
        author_flag = f"{author_name} <{author_email}>"
        cmt = git_runner(target_repo, ["commit", f"--author={author_flag}", "-m", "Deploy TapeLock dashboard"], 45)
        if cmt.returncode != 0:
            raise RuntimeError(f"git commit failed: {cmt.stderr.strip() or cmt.stdout.strip()}")
        push = _git_push_with_proxy_fallback(target_repo, ["push", "-u", "origin", branch], git_runner=git_runner)
        if push.returncode != 0 and _is_push_rejection(push):
            # A fresh remote whose deploy branch already exists with unrelated history (or a
            # stale local orphan tip): re-read the remote tip, then lease-force our first deploy.
            if _fetch_remote_branch(target_repo, branch, git_runner=git_runner):
                push = _git_push_with_proxy_fallback(
                    target_repo, ["push", "-u", "--force-with-lease", "origin", branch], git_runner=git_runner,
                )
    else:
        push = _amend_and_push_existing(target_repo, branch, git_runner)
    if push.returncode != 0:
        raise RuntimeError(f"git push failed: {push.stderr.strip() or push.stdout.strip()}")


def _write_staged_pages_files(target_repo: Path, src: Path, src_bytes: bytes, new_sha: str) -> None:  # CHANGED
    metadata = _pages_metadata(src, src_bytes, new_sha)  # CHANGED
    _atomic_write_bytes(target_repo / "index.html", src_bytes)
    _atomic_write_bytes(
        target_repo / "version.json",
        (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    if not (target_repo / ".nojekyll").exists():
        _atomic_write_bytes(target_repo / ".nojekyll", b"")


def _pages_metadata(src: Path, src_bytes: bytes, sha: str) -> Dict[str, str]:  # CHANGED
    metadata = {"sha256": sha, "generated_at": _read_generated_at_for_html(src, src_bytes, sha)}
    if match := re.search(rb'<meta name="tapelock-revision" content="([0-9a-f]{64})"', src_bytes[:65536]):
        metadata["revision"] = match[1].decode("ascii")
    return metadata


def _advertised_pages_commit(repo: Path, branch: str, runner: GitRunner) -> Optional[tuple[str, str]]:  # CHANGED
    ref = f"refs/heads/{branch}"
    destination = runner(repo, ["remote", "get-url", "--push", "origin"], 45)  # CHANGED
    if destination.returncode or not destination.stdout.strip():
        return None
    url = destination.stdout.strip()
    remote = _git_push_with_proxy_fallback(repo, ["ls-remote", "--exit-code", "--", url, ref], git_runner=runner)
    fields = remote.stdout.split()
    if remote.returncode or len(fields) != 2 or fields[1] != ref:
        return None
    oid = fields[0]
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
        return None
    return url, oid


def _remote_pages_match(  # CHANGED
    repo: Path, branch: str, src: Path, content: bytes, sha: str, runner: GitRunner,
) -> bool:
    expected = _pages_metadata(src, content, sha)
    advertised = _advertised_pages_commit(repo, branch, runner)
    if "revision" not in expected or advertised is None:
        return False
    url, oid = advertised
    manifest = runner(repo, ["show", f"{oid}:version.json"], 45)
    if manifest.returncode:
        fetched = _git_push_with_proxy_fallback(
            repo, ["fetch", "--no-tags", "--no-write-fetch-head", "--", url, oid], git_runner=runner,
        )
        if fetched.returncode:
            return False
        manifest = runner(repo, ["show", f"{oid}:version.json"], 45)
    if manifest.returncode:
        return False
    try:
        if json.loads(manifest.stdout) != expected:
            return False
    except ValueError:
        return False
    blob = runner(repo, ["rev-parse", "--verify", f"{oid}:index.html"], 45)
    blob_hash = hashlib.new("sha1" if len(oid) == 40 else "sha256")
    blob_hash.update(f"blob {len(content)}\0".encode("ascii"))
    blob_hash.update(content)
    return blob.returncode == 0 and blob.stdout.strip() == blob_hash.hexdigest()


def _publish_with_lock(
    src: Path,
    src_bytes: bytes,
    new_sha: str,
    target_repo: Path,
    remote_url: str,
    branch: str,
    min_interval_sec: Optional[float],
    force: bool,
    author_name: str,
    author_email: str,
    runner: GitRunner,
    now_fn: Callable[[], float],
    verify_unchanged: bool,  # CHANGED
    reconcile_sha: Optional[str],  # CHANGED
) -> Dict[str, Any]:
    _ensure_repo_initialized(target_repo, remote_url, branch, author_name, author_email, git_runner=runner)
    if reconcile_sha is not None:  # CHANGED
        verified = reconcile_sha == new_sha and _remote_pages_match(target_repo, branch, src, src_bytes, new_sha, runner)
        return {"ok": True, "skipped": True, "reason": "unchanged", "sha256": new_sha, "remote_verified": verified}
    has_head = runner(target_repo, ["rev-parse", "--verify", "HEAD"], 45).returncode == 0
    ts_marker = target_repo / ".git" / "tapelock_last_pushed_ts"
    if (throttled := _check_throttle(ts_marker, _resolve_min_interval_sec(min_interval_sec), has_head, force, now_fn(), new_sha)) is not None:
        return throttled
    if _is_unchanged_commit(target_repo, new_sha, has_head, runner):
        result = {"ok": True, "skipped": True, "reason": "unchanged", "sha256": new_sha}  # CHANGED
        if verify_unchanged:  # CHANGED
            result["remote_verified"] = _remote_pages_match(target_repo, branch, src, src_bytes, new_sha, runner)
        return result  # CHANGED
    _write_staged_pages_files(target_repo, src, src_bytes, new_sha)  # CHANGED
    _commit_and_push_pages(target_repo, branch, has_head, author_name, author_email, runner)
    _atomic_write_bytes(target_repo / ".git" / "tapelock_last_pushed_sha256", new_sha.encode("utf-8"))
    _atomic_write_bytes(ts_marker, f"{now_fn():.6f}".encode("utf-8"))
    return {"ok": True, "skipped": False, "sha256": new_sha, "bytes": len(src_bytes), "repo_dir": str(target_repo), "remote_url": remote_url}


def _resolve_publish_lock_dir(target_repo: Path, repo_dir: Optional[Union[str, Path]], lock_dir: Optional[Union[str, Path]]) -> Path:
    base = Path(lock_dir) if lock_dir is not None else (target_repo.parent if repo_dir is not None else DEFAULT_LOCK_DIR)
    try:
        return _validate_target_repo(base)
    except ValueError:
        return DEFAULT_LOCK_DIR


def publish_to_github_pages(
    html_path: Union[str, Path],
    repo_dir: Optional[Union[str, Path]] = None,
    remote_url: str = DEFAULT_REMOTE_URL,
    branch: str = DEFAULT_BRANCH,
    min_interval_sec: Optional[float] = None,
    force: bool = False,
    dry_run: bool = False,
    lock_dir: Optional[Union[str, Path]] = None,
    author_name: str = DEFAULT_AUTHOR_NAME,
    author_email: str = DEFAULT_AUTHOR_EMAIL,
    git_runner: Optional[GitRunner] = None,
    now_fn: Callable[[], float] = time.time,
    *,
    verify_unchanged: bool = False,  # CHANGED
    reconcile_sha: Optional[str] = None,  # CHANGED
) -> Dict[str, Any]:
    """Copy dashboard.html -> index.html + version.json in isolated gh_pages_repo and push safely."""
    src = Path(html_path)
    if not src.exists() or not src.is_file():
        return {"ok": False, "error": f"Source HTML not found: {src}"}
    target_repo = Path(repo_dir) if repo_dir is not None else DEFAULT_REPO_DIR
    try:
        _validate_target_repo(target_repo)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    src_bytes = src.read_bytes()
    new_sha = hashlib.sha256(src_bytes).hexdigest()
    if dry_run:
        return {"ok": True, "skipped": False, "dry_run": True, "sha256": new_sha, "bytes": len(src_bytes), "repo_dir": str(target_repo)}
    lock_base = _resolve_publish_lock_dir(target_repo, repo_dir, lock_dir)
    lock_file = _acquire_publish_lock(lock_base / "gh_pages_publish.lock")
    if lock_file is None:
        return {"ok": True, "skipped": True, "reason": "locked"}
    try:
        return _publish_with_lock(
            src, src_bytes, new_sha, target_repo, remote_url, branch, min_interval_sec,
            force, author_name, author_email, git_runner or _default_git_runner, now_fn,
            verify_unchanged, reconcile_sha,  # CHANGED
        )
    except Exception as exc:
        logger.warning("GitHub Pages publish failed (non-fatal): %s", exc)
        return {"ok": False, "error": str(exc)}
    finally:
        _release_publish_lock(lock_file)
