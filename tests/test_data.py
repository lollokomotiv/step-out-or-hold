"""Tests for the data loader.

Offline tests run by default. Tests that download data are marked `network`:
    pytest -m network
"""
import io
import json

import pandas as pd
import pytest

from step_out_or_hold import data


def test_file_url_is_pinned_to_the_data_commit():
    url = data.file_url("matches/1886347/1886347_match.json")
    assert url == (f"https://github.com/SkillCorner/opendata/raw/{data.DATA_COMMIT}"
                   "/data/matches/1886347/1886347_match.json")


def test_fetch_reads_from_cache_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("STEP_OUT_OR_HOLD_CACHE", str(tmp_path))
    cached = data.cache_dir() / "matches.json"
    cached.parent.mkdir(parents=True)
    cached.write_text("[]")

    def no_network(*args, **kwargs):
        raise AssertionError("fetch went to the network although the file was cached")

    monkeypatch.setattr(data.urllib.request, "urlopen", no_network)
    assert data.fetch("matches.json") == cached


def test_fetch_rejects_a_git_lfs_pointer(tmp_path, monkeypatch):
    monkeypatch.setenv("STEP_OUT_OR_HOLD_CACHE", str(tmp_path))
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 89280839\n"
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(pointer))
    with pytest.raises(RuntimeError, match="LFS pointer"):
        data.fetch("matches/1/1_tracking_extrapolated.jsonl")
    assert not (data.cache_dir() / "matches/1/1_tracking_extrapolated.jsonl").exists()


def test_read_tracking_splits_players_and_ball(tmp_path):
    frames = [
        {"frame": 0, "timestamp": None, "period": None,
         "ball_data": {"x": None, "y": None, "z": None, "is_detected": None}, "player_data": []},
        {"frame": 1, "timestamp": "00:00:00.10", "period": 1,
         "ball_data": {"x": 0.5, "y": -1.0, "z": 0.1, "is_detected": True},
         "player_data": [{"player_id": 7, "x": 10.0, "y": 2.0, "is_detected": True},
                         {"player_id": 9, "x": -3.0, "y": 4.5, "is_detected": False}]},
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(f) for f in frames) + "\n")

    players, ball = data.read_tracking(path)

    assert list(players.columns) == ["frame", "period", "player_id", "x", "y", "is_detected"]
    assert players.to_dict("list") == {"frame": [1, 1], "period": [1, 1], "player_id": [7, 9],
                                       "x": [10.0, -3.0], "y": [2.0, 4.5], "is_detected": [True, False]}
    assert list(ball.columns) == ["frame", "period", "x", "y", "z", "is_detected"]
    assert ball.frame.tolist() == [0, 1]
    assert pd.isna(ball.period.iloc[0]) and ball.period.iloc[1] == 1
    assert pd.isna(ball.x.iloc[0]) and ball.x.iloc[1] == 0.5


@pytest.mark.network
def test_load_match_downloads_one_match():
    m = data.load_match(1886347)
    assert m.match_id == 1886347
    assert {"players", "pitch_length", "pitch_width"} <= set(m.meta)
    assert m.players.is_detected.dtype == bool
    assert m.ball.frame.is_monotonic_increasing
    needed = {"event_id", "event_type", "event_subtype", "frame_start", "frame_end", "frame_physical_start",
              "player_id", "team_id", "associated_player_possession_event_id", "pass_direction", "channel_start",
              "team_in_possession_phase_type", "game_state"}
    assert needed <= set(m.events.columns)


@pytest.mark.network
def test_match_ids_lists_the_twenty_matches():
    ids = data.match_ids()
    assert len(ids) == 20 and 1886347 in ids
