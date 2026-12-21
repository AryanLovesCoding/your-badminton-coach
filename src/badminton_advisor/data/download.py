"""Download the raw datasets (ShuttleSet, ShuttleSet22, CoachAI pro skeletons) via a sparse git clone.

Nothing here is committed to this repo: raw data lives in data/raw/ (git-ignored).
Source: https://github.com/wywyWang/CoachAI-Projects (MIT licensed code; the datasets are released
for research use, please cite the ShuttleSet papers - see README).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import RAW_DIR

REPO_URL = "https://github.com/wywyWang/CoachAI-Projects.git"
REPO_DIR = RAW_DIR / "CoachAI-Projects"

SKELETON_BASE = "Visualization Platform/preprocessing/skeleton predict/data"
SPARSE_PATTERNS = [
    "/ShuttleSet/",
    "/CoachAI-Challenge-IJCAI2023/ShuttleSet22/",
    f"/{SKELETON_BASE}/18ENG_TC/player_skeleton/top_player_skeleton.csv",
    f"/{SKELETON_BASE}/18ENG_TC/player_skeleton/bottom_player_skeleton.csv",
    f"/{SKELETON_BASE}/18IND_TC/player_skeleton/top_player_box_poses.csv",
    f"/{SKELETON_BASE}/18IND_TC/player_skeleton/bot_player_box_poses.csv",
    "/LICENSE",
    "/CITATIONS.bib",
]


def _git(*args: str, cwd: Path | None = None) -> None:
    cmd = ["git", "-c", "gc.auto=0", *args]
    subprocess.run(cmd, cwd=cwd, check=True)


def shuttleset_dirs(repo_dir: Path = REPO_DIR) -> list[Path]:
    return [repo_dir / "ShuttleSet" / "set", repo_dir / "CoachAI-Challenge-IJCAI2023" / "ShuttleSet22" / "set"]


def skeleton_files(repo_dir: Path = REPO_DIR) -> dict[str, Path]:
    b = repo_dir / SKELETON_BASE
    return {
        "18ENG_top": b / "18ENG_TC/player_skeleton/top_player_skeleton.csv",
        "18ENG_bottom": b / "18ENG_TC/player_skeleton/bottom_player_skeleton.csv",
        "18IND_top": b / "18IND_TC/player_skeleton/top_player_box_poses.csv",
        "18IND_bottom": b / "18IND_TC/player_skeleton/bot_player_box_poses.csv",
    }


def is_downloaded(repo_dir: Path = REPO_DIR) -> bool:
    return all((d / "match.csv").exists() for d in shuttleset_dirs(repo_dir))


def download(force: bool = False, repo_dir: Path = REPO_DIR) -> Path:
    """Sparse, blob-filtered shallow clone: only the folders we need are fetched (~15 MB)."""
    if is_downloaded(repo_dir) and not force:
        print(f"[download] already present at {repo_dir}")
        return repo_dir
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] cloning {REPO_URL} (sparse) -> {repo_dir}")
    _git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO_URL, str(repo_dir))
    _git("sparse-checkout", "init", "--no-cone", cwd=repo_dir)
    patterns_file = repo_dir / ".git" / "info" / "sparse-checkout"
    patterns_file.write_text("\n".join(SPARSE_PATTERNS) + "\n", encoding="utf-8")
    _git("checkout", cwd=repo_dir)
    if not is_downloaded(repo_dir):
        raise RuntimeError("ShuttleSet files missing after clone - check network access to github.com")
    n = sum(1 for d in shuttleset_dirs(repo_dir) for _ in d.glob("*/set*.csv"))
    print(f"[download] done: {n} set CSV files")
    return repo_dir
