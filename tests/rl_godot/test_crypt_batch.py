"""The game is stood in for by a small script that reads and writes the same files."""

from __future__ import annotations

import json
import random
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rl_godot.crypt_batch import (
    CryptJob,
    CryptKnobs,
    load_results,
    play_batch,
    sample_knobs,
    split_jobs,
    summarise,
    unfinished,
)

KNOBS = CryptKnobs(7, 0.25, 2, 4, 0.5, 1.0, 1.0, 1.0, 2, 2.0)


def _job(level_id: str = "a", runs: int = 3, first_run_seed: int = 0) -> CryptJob:
    return CryptJob(level_id, KNOBS, 1, "scripted", runs, first_run_seed)


def _run_keys(jobs: list[CryptJob]) -> list[tuple[str, int]]:
    return sorted(
        (job.level_id, job.first_run_seed + index)
        for job in jobs
        for index in range(job.runs)
    )


@pytest.fixture
def fake_game(tmp_path: Path) -> list[str]:
    """Wins even run seeds. Dies with exit code 1 on a level called "broken"."""
    script = tmp_path / "fake_game.py"
    script.write_text(
        textwrap.dedent("""
            import json, sys

            args = dict(arg.split("=", 1) for arg in sys.argv if "=" in arg)
            with open(args["--crypt-results"], "a") as results:
                for line in open(args["--crypt-jobs"]):
                    job = json.loads(line)
                    if job["level_id"] == "broken":
                        print("Crypt: job line 1: Rooms is 11")
                        sys.exit(1)
                    for index in range(job["runs"]):
                        seed = job["first_run_seed"] + index
                        room = {"room": 0, "seconds": 2.0, "damage_taken": 1.0,
                                "kills": 0, "healing_used": 0}
                        results.write(json.dumps({
                            "level_id": job["level_id"], "level_seed": job["level_seed"],
                            "run_seed": seed, "bot": job["bot"],
                            "outcome": "died" if seed % 2 else "won", "seconds": 2.0,
                            "damage_taken": 1.0, "lowest_health": 19.0,
                            "killed_by": None, "death_position": None, "rooms": [room],
                            "build": "b", "config": "c"}) + "\\n")
            """)
    )
    return [sys.executable, str(script)]


@given(
    runs=st.lists(st.integers(1, 40), min_size=1, max_size=8),
    pieces=st.integers(1, 12),
)
def test_split_jobs_plays_every_run_once(runs: list[int], pieces: int) -> None:
    jobs = [_job(str(index), count, 100) for index, count in enumerate(runs)]
    piles = split_jobs(jobs, pieces)

    assert len(piles) <= pieces
    assert _run_keys([job for pile in piles for job in pile]) == _run_keys(jobs)


def test_split_jobs_keeps_small_jobs_whole() -> None:
    jobs = [_job(str(index), runs=5) for index in range(8)]

    assert sorted(len(pile) for pile in split_jobs(jobs, 4)) == [2, 2, 2, 2]


def test_play_batch_returns_sorted_results(
    fake_game: list[str], tmp_path: Path
) -> None:
    jobs = [_job("b", runs=5), _job("a", runs=2, first_run_seed=10)]
    results = play_batch(jobs, fake_game, tmp_path / "out", workers=2)

    assert [(run.level_id, run.run_seed) for run in results] == _run_keys(jobs)
    assert results[0].rooms[0].seconds == 2.0


def test_play_batch_resumes_after_a_cut_off_line(
    fake_game: list[str], tmp_path: Path
) -> None:
    jobs, out = [_job(runs=6)], tmp_path / "out"
    whole = play_batch(jobs, fake_game, out, workers=1)
    parts = sorted((out / "parts").glob("*.results.jsonl"))
    for part in parts[1:]:
        part.unlink()
    parts[0].write_text(parts[0].read_text().rstrip("\n")[:-20])

    assert play_batch(jobs, fake_game, out, workers=1) == whole


def test_play_batch_reports_why_the_game_stopped(
    fake_game: list[str], tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="Rooms is 11"):
        play_batch([_job("broken")], fake_game, tmp_path / "out", workers=1)


def test_play_batch_accepts_a_crash_after_the_last_run(
    fake_game: list[str], tmp_path: Path
) -> None:
    script = Path(fake_game[1])
    script.write_text(script.read_text() + "\nsys.exit(134)\n")

    assert len(play_batch([_job()], fake_game, tmp_path / "out", workers=1)) == 3


def test_play_batch_refuses_a_folder_with_other_jobs(
    fake_game: list[str], tmp_path: Path
) -> None:
    play_batch([_job()], fake_game, tmp_path / "out", workers=1)

    with pytest.raises(ValueError, match="different jobs"):
        play_batch([_job(runs=4)], fake_game, tmp_path / "out", workers=1)


def test_play_batch_refuses_duplicate_levels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="same level_id"):
        play_batch([_job(), _job()], [], tmp_path / "out", workers=1)


def test_load_results_refuses_mixed_builds(
    fake_game: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    play_batch([_job(runs=1)], fake_game, out, workers=1)
    part = next((out / "parts").glob("*.results.jsonl"))
    other = json.loads(part.read_text()) | {"build": "newer"}
    part.with_name("99999.results.jsonl").write_text(json.dumps(other) + "\n")

    with pytest.raises(RuntimeError, match="2 versions"):
        load_results(out)


def test_unfinished_keeps_only_the_gaps(fake_game: list[str], tmp_path: Path) -> None:
    job = _job(runs=6)
    results = play_batch([job], fake_game, tmp_path / "out", workers=1)
    kept = [run for run in results if run.run_seed in (0, 3)]

    assert unfinished([job], kept) == [
        replace(job, first_run_seed=1, runs=2),
        replace(job, first_run_seed=4, runs=2),
    ]


def test_summarise(fake_game: list[str], tmp_path: Path) -> None:
    results = play_batch([_job(runs=4)], fake_game, tmp_path / "out", workers=1)
    summary = summarise(results)["a", "scripted"]

    assert (summary.runs, summary.clear_rate, summary.mean_seconds) == (4, 0.5, 2.0)


def test_sample_knobs_reads_the_ranges(tmp_path: Path) -> None:
    config = tmp_path / "crypt.cfg"
    whole = ("rooms", "cover_per_room", "enemy_budget", "healing")
    real = ("extra_door_chance", "budget_growth", "enemy_share", "elite_strength")
    config.write_text(
        '; A comment\n[hero]\nattack = "ranged"\n'
        + "".join(f"[{knob}]\nmin = 2\nmax = 3\n" for knob in whole)
        + "".join(f"[{knob}]\nmin = 0.5\nmax = 0.5\n" for knob in real)
    )
    knobs = sample_knobs(random.Random(0), config)

    assert knobs.rooms in (2, 3)
    assert knobs.brute_share == 0.5
