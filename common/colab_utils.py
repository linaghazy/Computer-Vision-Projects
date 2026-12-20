"""Google Colab <-> GitHub helpers. Nothing here ever stores a password or token in a file or in the repo."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def in_colab() -> bool:
    return "google.colab" in sys.modules


def _run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])}... failed:\n{r.stderr.strip() or r.stdout.strip()}")
    return r


def setup_repo(repo_url: str, folder: str, workdir="/content/repo"):
    """In Colab: clone (or update) your public repo, cd into it and put the code on sys.path.
    Locally: just find the repo root. Returns the project directory (Path)."""
    if in_colab():
        if not os.path.isdir(workdir):
            _run(["git", "clone", repo_url, workdir])
        else:
            _run(["git", "pull", "--ff-only"], cwd=workdir, check=False)
        os.chdir(workdir)
    root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "common").is_dir())
    sys.path[:0] = [str(root), str(root / folder / "src")]
    return root / folder


def mount_drive(path="/content/drive"):
    """Optional: keep big files (datasets, trained models) on Google Drive instead of in GitHub."""
    from google.colab import drive
    drive.mount(path)
    return path


def setup_kaggle():
    """Upload your kaggle.json (Kaggle > Settings > Create New Token) when asked. It is kept only in this Colab VM
    (~/.kaggle/kaggle.json) - NEVER commit it to GitHub."""
    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return
    from google.colab import files
    up = files.upload()
    (Path.home() / ".kaggle").mkdir(exist_ok=True)
    shutil.move(next(iter(up)), Path.home() / ".kaggle" / "kaggle.json")
    os.chmod(Path.home() / ".kaggle" / "kaggle.json", 0o600)


def kaggle_download(slug: str, dest: str):
    """e.g. kaggle_download('paultimothymooney/chest-xray-pneumonia', 'data')"""
    Path(dest).mkdir(parents=True, exist_ok=True)
    _run(["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"])
    return dest


def push_to_github(repo_dir, paths, message, repo_url=None, token=None, branch="main",
                   user_name="CSE381 student", user_email="student@example.com"):
    """Commit `paths` (relative to repo_dir) and push. In Colab you are asked for a GitHub personal access token
    (GitHub > Settings > Developer settings > Fine-grained token, 'Contents: read & write' on this repo only).
    The token is typed into a hidden prompt, used for this one push, and never written to a file."""
    repo_dir = str(repo_dir)
    origin = repo_url or _run(["git", "remote", "get-url", "origin"], cwd=repo_dir).stdout.strip()
    clean = origin.split("@")[-1] if "@" in origin and origin.startswith("https://") else origin
    if clean.startswith("github.com"):
        clean = "https://" + clean
    push_url = clean
    if clean.startswith("https://") and token is None and in_colab():
        from getpass import getpass
        token = getpass("GitHub token (hidden, not saved): ")
    if token and clean.startswith("https://"):
        push_url = clean.replace("https://", f"https://x-access-token:{token}@")
    _run(["git", "config", "user.name", user_name], cwd=repo_dir)
    _run(["git", "config", "user.email", user_email], cwd=repo_dir)
    for p in paths:
        _run(["git", "add", "--", str(p)], cwd=repo_dir)
    if not _run(["git", "status", "--porcelain"], cwd=repo_dir).stdout.strip():
        return "nothing new to commit"
    _run(["git", "commit", "-m", message], cwd=repo_dir)
    _run(["git", "pull", "--rebase", push_url, branch], cwd=repo_dir, check=False)
    r = _run(["git", "push", push_url, f"HEAD:{branch}"], cwd=repo_dir, check=False)
    if r.returncode != 0:
        err = (r.stderr or "").replace(token or "<none>", "***")
        raise RuntimeError("push failed (is the repo public / does the token have write access?):\n" + err)
    return "pushed"
