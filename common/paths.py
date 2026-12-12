import subprocess
import zipfile
from pathlib import Path


def get_repo_root() -> Path:
    """Return the repo root via git, falling back to the package's parent when
    running outside a git repo (e.g. on a remote training pod)."""
    try:
        return Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except subprocess.CalledProcessError:
        return Path(__file__).parent.parent


def get_data_dir() -> Path:
    return get_repo_root() / "data"


def download_competition(
    slug: str, target_dir: Path | None = None, force: bool = False
) -> Path:
    """Download and unzip a Kaggle competition's files into <repo>/data/<slug>/.

    Requires the competition rules to be accepted on kaggle.com first (else HTTP 403).
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    target_dir = target_dir or get_data_dir() / slug
    if target_dir.exists() and any(target_dir.glob("*.csv")) and not force:
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(slug, path=str(target_dir), force=force, quiet=False)

    archive_path = target_dir / f"{slug}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(target_dir)
    archive_path.unlink()
    return target_dir
