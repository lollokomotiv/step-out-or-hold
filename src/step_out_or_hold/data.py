"""Load SkillCorner open data at a fixed commit, with a local cache.

Files are read from https://github.com/SkillCorner/opendata at DATA_COMMIT, so every run
sees the same data. GitHub serves Git LFS files (the tracking) through a redirect, so
git-lfs is not needed. Each file is downloaded once into the cache directory
(~/.cache/step_out_or_hold, or the STEP_OUT_OR_HOLD_CACHE environment variable).

Why not kloppy: `kloppy.skillcorner.load_open_data` drops `is_detected` (observed vs
extrapolated position, PySport/kloppy#668 still open) and always reads the `master`
branch, so the data commit cannot be pinned. kloppy has no reader for SkillCorner dynamic
events either.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
_BASE_URL = "https://github.com/SkillCorner/opendata/raw/{commit}/data/{path}"
_LFS_POINTER = b"version https://git-lfs"


@dataclass(frozen=True)
class Match:
    """One match. Coordinates in metres, origin at the centre spot, 10 frames per second."""

    match_id: int
    meta: dict              # match.json: players, teams, pitch size
    players: pd.DataFrame   # one row per frame and player: frame, period, player_id, x, y, is_detected
    ball: pd.DataFrame      # one row per frame: frame, period, x, y, z, is_detected
    events: pd.DataFrame    # dynamic events CSV, as published


def cache_dir() -> Path:
    root = os.environ.get("STEP_OUT_OR_HOLD_CACHE") or Path.home() / ".cache" / "step_out_or_hold"
    return Path(root) / DATA_COMMIT[:7]


def file_url(path: str) -> str:
    """URL of a file under data/ in the SkillCorner open data repository, at DATA_COMMIT."""
    return _BASE_URL.format(commit=DATA_COMMIT, path=path)


def fetch(path: str) -> Path:
    """Local copy of a file under data/, downloaded on first use."""
    local = cache_dir() / path
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(file_url(path), headers={"User-Agent": "step-out-or-hold"})
    with urllib.request.urlopen(request, timeout=120) as response, \
            tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as tmp:
        shutil.copyfileobj(response, tmp, length=1 << 20)
    tmp_path = Path(tmp.name)
    with tmp_path.open("rb") as fh:
        head = fh.read(len(_LFS_POINTER))
    if head == _LFS_POINTER:
        tmp_path.unlink()
        raise RuntimeError(f"{file_url(path)} returned a Git LFS pointer instead of the file")
    os.replace(tmp_path, local)
    return local


def match_ids() -> list[int]:
    """Ids of the matches in the open data."""
    with fetch("matches.json").open() as fh:
        return sorted(int(m["id"]) for m in json.load(fh))


def read_tracking(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Players (one row per frame and player) and ball (one row per frame) from a tracking JSONL."""
    players, ball = [], []
    with Path(path).open() as fh:
        for line in fh:
            if not line.strip():
                continue
            fr = json.loads(line)
            f, period, b = fr["frame"], fr["period"], fr["ball_data"] or {}
            ball.append((f, period, b.get("x"), b.get("y"), b.get("z"), b.get("is_detected")))
            players.extend((f, period, p["player_id"], p["x"], p["y"], p["is_detected"]) for p in fr["player_data"])

    P = pd.DataFrame(players, columns=["frame", "period", "player_id", "x", "y", "is_detected"])
    P = P.astype({"frame": "int64", "period": "Int64", "player_id": "int64", "x": "float64", "y": "float64"})
    P["is_detected"] = P.is_detected.astype("boolean")
    if not P.is_detected.hasnans:
        P["is_detected"] = P.is_detected.astype(bool)

    B = pd.DataFrame(ball, columns=["frame", "period", "x", "y", "z", "is_detected"])
    B = B.astype({"frame": "int64", "period": "Int64", "x": "float64", "y": "float64", "z": "float64",
                  "is_detected": "boolean"})
    return P, B


def load_match(match_id: int) -> Match:
    """Metadata, tracking and dynamic events of one match."""
    base = f"matches/{match_id}/{match_id}"
    with fetch(f"{base}_match.json").open() as fh:
        meta = json.load(fh)
    players, ball = read_tracking(fetch(f"{base}_tracking_extrapolated.jsonl"))
    events = pd.read_csv(fetch(f"{base}_dynamic_events.csv"), low_memory=False)
    return Match(int(match_id), meta, players, ball, events)
