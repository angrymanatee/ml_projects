"""Play batches of generated Crypt levels in headless Godot and read back the results.

Levels go in as knobs and a seed, and metrics come out. Godot plays on its own, so this
doesn't use godot_rl. Check the speed on random levels with:
    uv run python -m rl_godot.crypt_batch --output-dir /tmp/crypt --levels 200 --runs 5
"""

from __future__ import annotations

import configparser
import json
import os
import random
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean
from typing import Annotated

import typer

app = typer.Typer(add_completion=False)

MAZE_BOTS = Path("/Users/sauron/GodotProjects/maze_bots")

# The target in the step 1 design, across all copies.
TARGET_GAME_SECONDS_PER_SECOND = 125.0

# More pieces than copies, so copies that draw quick levels don't sit idle at the end.
_PIECES_PER_WORKER = 4

# Only there to catch a copy that hangs: far longer than any healthy one could take.
_MAX_SECONDS_PER_RUN = 60.0


@dataclass(frozen=True)
class CryptKnobs:
    """The settings that shape a level. maze_bots rejects values outside its crypt.cfg."""

    rooms: int
    extra_door_chance: float
    cover_per_room: int
    enemy_budget: int
    budget_growth: float
    swarmer_share: float
    shooter_share: float
    brute_share: float
    healing: int
    elite_strength: float


@dataclass(frozen=True)
class CryptJob:
    """One level, played `runs` times with run seeds counting up from `first_run_seed`.

    `level_id` is your own name for the level. `bot` is a hero maze_bots knows, such as
    "scripted".
    """

    level_id: str
    knobs: CryptKnobs
    level_seed: int
    bot: str
    runs: int
    first_run_seed: int = 0


@dataclass(frozen=True)
class RoomStats:
    """What happened in one room. `healing_used` counts pickups."""

    room: int
    seconds: float
    damage_taken: float
    kills: int
    healing_used: int


@dataclass(frozen=True)
class CryptResult:
    """One run. `outcome` is "won", "died" or "timed_out".

    `killed_by` and `death_position` (world x and z, in metres) are None unless the hero
    died. `build` and `config` identify the game code and crypt.cfg.
    """

    level_id: str
    level_seed: int
    run_seed: int
    bot: str
    outcome: str
    seconds: float
    damage_taken: float
    lowest_health: float
    killed_by: str | None
    death_position: list[float] | None
    rooms: list[RoomStats]
    build: str
    config: str


@dataclass(frozen=True)
class LevelSummary:
    """Averages over every run of one level by one bot."""

    runs: int
    clear_rate: float
    mean_seconds: float
    mean_damage_taken: float


def sample_knobs(rng: random.Random, crypt_config: Path) -> CryptKnobs:
    """Draw every knob evenly across its full range in maze_bots' crypt.cfg."""
    config = configparser.ConfigParser()
    config.read_string(crypt_config.read_text())

    def draw(knob: str) -> float:
        return rng.uniform(config.getfloat(knob, "min"), config.getfloat(knob, "max"))

    def draw_int(knob: str) -> int:
        return rng.randint(config.getint(knob, "min"), config.getint(knob, "max"))

    return CryptKnobs(
        rooms=draw_int("rooms"),
        extra_door_chance=draw("extra_door_chance"),
        cover_per_room=draw_int("cover_per_room"),
        enemy_budget=draw_int("enemy_budget"),
        budget_growth=draw("budget_growth"),
        swarmer_share=draw("enemy_share"),
        shooter_share=draw("enemy_share"),
        brute_share=draw("enemy_share"),
        healing=draw_int("healing"),
        elite_strength=draw("elite_strength"),
    )


def split_jobs(jobs: Sequence[CryptJob], pieces: int) -> list[list[CryptJob]]:
    """Deal jobs into up to `pieces` lists of similar run counts.

    A job is cut up only if it is bigger than a fair share, because a copy of the game
    builds each level once however often it plays it.
    """
    fair_share = max(1, -(-sum(job.runs for job in jobs) // pieces))
    cut = [
        replace(
            job,
            first_run_seed=job.first_run_seed + start,
            runs=min(fair_share, job.runs - start),
        )
        for job in jobs
        for start in range(0, job.runs, fair_share)
    ]
    piles: list[list[CryptJob]] = [[] for _ in range(pieces)]
    for job in sorted(cut, key=lambda job: -job.runs):
        min(piles, key=lambda pile: sum(other.runs for other in pile)).append(job)
    return [pile for pile in piles if pile]


def load_results(output_dir: Path) -> list[CryptResult]:
    """Read every finished run in a batch's folder, sorted by level, bot and run seed.

    Raises RuntimeError if they came from different versions of the game.
    """
    results = []
    for path in sorted((output_dir / "parts").glob("*.results.jsonl")):
        # Without its newline, a last line was cut short when the game was stopped.
        for line in path.read_text().split("\n")[:-1]:
            fields = json.loads(line)
            fields["rooms"] = [RoomStats(**room) for room in fields["rooms"]]
            results.append(CryptResult(**fields))
    versions = {(result.build, result.config) for result in results}
    if len(versions) > 1:
        raise RuntimeError(
            f"{output_dir} mixes results from {len(versions)} versions of maze_bots. "
            "Start again in a new folder."
        )
    return sorted(results, key=lambda run: (run.level_id, run.bot, run.run_seed))


def unfinished(
    jobs: Iterable[CryptJob], results: Iterable[CryptResult]
) -> list[CryptJob]:
    """Cut the jobs down to the runs that have no result yet."""
    done = defaultdict(set)
    for result in results:
        done[result.level_id, result.bot].add(result.run_seed)
    left = []
    for job in jobs:
        start = None
        end = job.first_run_seed + job.runs
        for seed in range(job.first_run_seed, end + 1):
            missing = seed < end and seed not in done[job.level_id, job.bot]
            if missing and start is None:
                start = seed
            elif not missing and start is not None:
                left.append(replace(job, first_run_seed=start, runs=seed - start))
                start = None
    return left


def play_batch(
    jobs: Sequence[CryptJob], launch: Sequence[str], output_dir: Path, workers: int
) -> list[CryptResult]:
    """Play every job across `workers` copies of the game and return one result per run.

    `launch` is the command that starts maze_bots, before any arguments for a batch. Call
    this again with the same jobs and folder after an interruption, and it plays only the
    runs that are missing. Raises RuntimeError if a copy of the game fails.
    """
    if len({(job.level_id, job.bot) for job in jobs}) < len(jobs):
        raise ValueError("Two jobs have the same level_id and bot")
    _claim_folder(output_dir, jobs)
    left = unfinished(jobs, load_results(output_dir))
    if left:
        _play_pieces(
            split_jobs(left, workers * _PIECES_PER_WORKER), launch, output_dir, workers
        )
    results = load_results(output_dir)
    still_left = unfinished(jobs, results)
    if still_left:
        raise RuntimeError(f"{sum(job.runs for job in still_left)} runs have no result")
    return results


def summarise(results: Iterable[CryptResult]) -> dict[tuple[str, str], LevelSummary]:
    """Average each level's runs, keyed by (level_id, bot)."""
    runs_of = defaultdict(list)
    for result in results:
        runs_of[result.level_id, result.bot].append(result)
    return {
        key: LevelSummary(
            runs=len(runs),
            clear_rate=fmean(run.outcome == "won" for run in runs),
            mean_seconds=fmean(run.seconds for run in runs),
            mean_damage_taken=fmean(run.damage_taken for run in runs),
        )
        for key, runs in runs_of.items()
    }


def _to_lines(jobs: Iterable[CryptJob]) -> str:
    return "".join(json.dumps(asdict(job)) + "\n" for job in jobs)


def _claim_folder(output_dir: Path, jobs: Sequence[CryptJob]) -> None:
    """Record which jobs a folder holds, so results can't be mistaken for another batch's."""
    (output_dir / "parts").mkdir(parents=True, exist_ok=True)
    jobs_file = output_dir / "jobs.jsonl"
    if not jobs_file.exists():
        jobs_file.write_text(_to_lines(jobs))
    elif jobs_file.read_text() != _to_lines(jobs):
        raise ValueError(f"{output_dir} already holds a batch with different jobs")


def _play_pieces(
    pieces: list[list[CryptJob]], launch: Sequence[str], output_dir: Path, workers: int
) -> None:
    parts = output_dir / "parts"
    # Numbered on from any earlier attempt, whose results are kept.
    first = len(list(parts.glob("*.jobs.jsonl")))
    running: set[subprocess.Popen] = set()
    stopping = False

    def play(number: int, piece: list[CryptJob]) -> None:
        if stopping:
            return
        stem = (parts / f"{number:05d}").resolve()
        jobs_file = stem.with_suffix(".jobs.jsonl")
        jobs_file.write_text(_to_lines(piece))
        log = stem.with_suffix(".log")
        with log.open("w") as log_file:
            process = subprocess.Popen(
                [
                    *launch,
                    *("--headless", "--disable-render-loop", "--fixed-fps", "60"),
                    *("--", "--map=Crypt", f"--crypt-jobs={jobs_file}"),
                    f"--crypt-results={stem.with_suffix('.results.jsonl')}",
                ],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        running.add(process)
        runs = sum(job.runs for job in piece)
        try:
            code = process.wait(timeout=60.0 + runs * _MAX_SECONDS_PER_RUN)
        finally:
            if process.poll() is None:
                process.kill()
            running.discard(process)
        if code == 0 or stopping:
            return
        # Godot sometimes crashes while shutting down. That does no harm once every run has
        # been written, and a real error always stops the game before then.
        results = stem.with_suffix(".results.jsonl")
        written = results.read_text().count("\n") if results.exists() else 0
        if written < runs:
            lines = log.read_text().splitlines()
            reason = [line for line in lines if line.startswith("Crypt: ")] or lines
            raise RuntimeError(f"maze_bots exited with {code}: {reason[-1:]} See {log}")

    with ThreadPoolExecutor(workers) as pool:
        futures = [
            pool.submit(play, first + index, piece)
            for index, piece in enumerate(pieces)
        ]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            # Includes Ctrl-C. The other copies would otherwise play on to the end.
            stopping = True
            for process in list(running):
                process.terminate()
            raise


@app.command()
def main(
    output_dir: Annotated[Path, typer.Option(help="A new folder for the results")],
    levels: int = 200,
    runs: int = 5,
    workers: int = os.cpu_count() or 1,
    seed: int = 0,
    maze_bots: Path = MAZE_BOTS,
    godot: str = "godot-mono",
) -> None:
    """Play random levels with the scripted hero and report how fast that went."""
    if (output_dir / "jobs.jsonl").exists():
        raise typer.BadParameter(f"{output_dir} already holds a batch")
    if shutil.which(godot) is None:
        raise typer.BadParameter(f"{godot} isn't on the PATH")
    subprocess.run(
        ["dotnet", "build", "MazeBots.csproj", "--nologo", "--verbosity", "quiet"],
        cwd=maze_bots,
        check=True,
    )
    rng = random.Random(seed)
    jobs = [
        CryptJob(
            level_id=f"random-{index:05d}",
            knobs=sample_knobs(rng, maze_bots / "configs" / "crypt.cfg"),
            level_seed=index,
            bot="scripted",
            runs=runs,
        )
        for index in range(levels)
    ]
    start = time.perf_counter()
    results = play_batch(jobs, [godot, "--path", str(maze_bots)], output_dir, workers)
    elapsed = time.perf_counter() - start

    game_seconds = sum(result.seconds for result in results)
    speed = game_seconds / elapsed
    won = fmean(result.outcome == "won" for result in results)
    verdict = "meets" if speed >= TARGET_GAME_SECONDS_PER_SECOND else "misses"
    print(
        f"{len(results)} runs in {elapsed:.1f} s with {workers} copies. {won:.0%} won."
    )
    print(
        f"{speed:.0f} game-seconds per second, which {verdict} the target of "
        f"{TARGET_GAME_SECONDS_PER_SECOND:.0f}."
    )


if __name__ == "__main__":
    app()
