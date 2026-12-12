import sys
import types
import zipfile
from pathlib import Path

import pytest

from common import paths
from common.paths import download_competition, get_data_dir, get_repo_root


def test_get_repo_root_returns_path() -> None:
    root = get_repo_root()
    assert isinstance(root, Path)
    assert root.is_dir()


def test_get_repo_root_contains_pyproject() -> None:
    # Sanity check that we're pointing at the right repo root.
    assert (get_repo_root() / "pyproject.toml").exists()


def test_get_data_dir_is_under_repo_root() -> None:
    assert get_data_dir() == get_repo_root() / "data"


def test_get_data_dir_returns_path() -> None:
    assert isinstance(get_data_dir(), Path)


class FakeKaggleApi:
    """Stands in for KaggleApi: writes `<slug>.zip` containing `train.csv`."""

    download_calls: list[tuple[str, str, bool]] = []

    def authenticate(self) -> None:
        pass

    def competition_download_files(
        self, slug: str, path: str, force: bool, quiet: bool
    ) -> None:
        FakeKaggleApi.download_calls.append((slug, path, force))
        with zipfile.ZipFile(Path(path) / f"{slug}.zip", "w") as archive:
            archive.writestr("train.csv", "id,label\n1,0\n")


@pytest.fixture
def fake_kaggle(monkeypatch: pytest.MonkeyPatch) -> type[FakeKaggleApi]:
    # Inject a fake module rather than patching the real one: importing the real
    # `kaggle` package can attempt authentication at import time.
    FakeKaggleApi.download_calls = []
    fake_module = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_module.KaggleApi = FakeKaggleApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_module)
    return FakeKaggleApi


def test_download_competition_extracts_and_removes_archive(
    tmp_path: Path, fake_kaggle: type[FakeKaggleApi]
) -> None:
    target_dir = tmp_path / "comp"
    result = download_competition("comp", target_dir=target_dir)

    assert result == target_dir
    assert (target_dir / "train.csv").read_text() == "id,label\n1,0\n"
    assert not (target_dir / "comp.zip").exists()
    assert fake_kaggle.download_calls == [("comp", str(target_dir), False)]


def test_download_competition_skips_when_csvs_present(
    tmp_path: Path, fake_kaggle: type[FakeKaggleApi]
) -> None:
    (tmp_path / "existing.csv").write_text("x\n")

    assert download_competition("comp", target_dir=tmp_path) == tmp_path
    assert fake_kaggle.download_calls == []


def test_download_competition_ignores_non_csv_files_for_cache_check(
    tmp_path: Path, fake_kaggle: type[FakeKaggleApi]
) -> None:
    (tmp_path / "notes.txt").write_text("x\n")

    download_competition("comp", target_dir=tmp_path)
    assert len(fake_kaggle.download_calls) == 1


def test_download_competition_force_redownloads(
    tmp_path: Path, fake_kaggle: type[FakeKaggleApi]
) -> None:
    (tmp_path / "existing.csv").write_text("x\n")

    download_competition("comp", target_dir=tmp_path, force=True)
    assert fake_kaggle.download_calls == [("comp", str(tmp_path), True)]
    assert (tmp_path / "train.csv").exists()


def test_download_competition_defaults_to_data_dir_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_kaggle: type[FakeKaggleApi]
) -> None:
    monkeypatch.setattr(paths, "get_data_dir", lambda: tmp_path)

    result = download_competition("comp")
    assert result == tmp_path / "comp"
    assert (tmp_path / "comp" / "train.csv").exists()
