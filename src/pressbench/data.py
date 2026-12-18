"""Download, cache and parse the SkillCorner open data (A-League 2024/25, 20 matches)."""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
DATA_DIR = Path(os.environ.get("PRESSBENCH_DATA", Path(__file__).resolve().parents[2] / "data"))

MATCH_IDS = [1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435,
             1996436, 2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213,
             2016236, 2017461]


def _fetch(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 1000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"  downloading {path.name}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)


def download(match_id: int) -> Path:
    """Fetch the four files of one match into DATA_DIR (skips files already there)."""
    d = DATA_DIR / str(match_id)
    for f in ("match.json", "dynamic_events.csv", "phases_of_play.csv"):
        _fetch(f"{RAW}/matches/{match_id}/{match_id}_{f}", d / f"{match_id}_{f}")
    f = "tracking_extrapolated.jsonl"
    _fetch(f"{LFS}/matches/{match_id}/{match_id}_{f}", d / f"{match_id}_{f}")
    return d


@dataclass
class Match:
    match_id: int
    meta: dict
    home_id: int
    away_id: int
    pitch_length: float
    team_of: dict          # player id -> team id
    is_gk: dict            # player id -> bool
    frame0: int            # frame number of row 0 of the arrays
    period: np.ndarray     # (F,) 0 = not in play
    group: np.ndarray      # (F,) team id in possession or 0
    carrier: np.ndarray    # (F,) player id in possession or 0
    ball: np.ndarray       # (F, 2)
    pids: np.ndarray       # (P,) player ids, column order of xy
    xy: np.ndarray         # (F, P, 2) NaN when not on the pitch
    events: pd.DataFrame
    phases: pd.DataFrame

    def own_goal_sign(self, team_id: int, period: int) -> int:
        """+1 if `team_id` defends the goal at +x in this period, else -1."""
        side = self.meta["home_team_side"][period - 1]
        home_sign = 1 if side == "right_to_left" else -1
        return home_sign if team_id == self.home_id else -home_sign

    def row(self, frame: int) -> int:
        return frame - self.frame0


def load(match_id: int) -> Match:
    d = download(match_id)
    cache = d / f"{match_id}_tracking.npz"
    meta = json.loads((d / f"{match_id}_match.json").read_text(encoding="utf-8"))
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    is_gk = {p["id"]: p["player_role"]["acronym"] == "GK" for p in meta["players"]}
    if cache.exists():
        z = np.load(cache)
        frame0, period, group, carrier, ball, pids, xy = (int(z["frame0"]), z["period"], z["group"],
                                                          z["carrier"], z["ball"], z["pids"], z["xy"])
    else:
        lines = (d / f"{match_id}_tracking_extrapolated.jsonl").read_bytes().splitlines()
        frames = [orjson.loads(x) for x in lines]
        frame0 = frames[0]["frame"]
        F = frames[-1]["frame"] - frame0 + 1
        pids = np.array(sorted(team_of), dtype=np.int64)
        col = {p: i for i, p in enumerate(pids)}
        period = np.zeros(F, np.int8)
        group = np.zeros(F, np.int64)
        carrier = np.zeros(F, np.int64)
        ball = np.full((F, 2), np.nan, np.float32)
        xy = np.full((F, len(pids), 2), np.nan, np.float32)
        gmap = {"home team": home, "away team": away}
        for f in frames:
            r = f["frame"] - frame0
            period[r] = f["period"] or 0
            pos = f.get("possession") or {}
            group[r] = gmap.get(pos.get("group"), 0)
            carrier[r] = pos.get("player_id") or 0
            b = f.get("ball_data") or {}
            if b.get("x") is not None:
                ball[r] = (b["x"], b["y"])
            for p in f["player_data"]:
                c = col.get(p["player_id"])
                if c is not None:
                    xy[r, c] = (p["x"], p["y"])
        np.savez_compressed(cache, frame0=frame0, period=period, group=group, carrier=carrier,
                            ball=ball, pids=pids, xy=xy)
    events = pd.read_csv(d / f"{match_id}_dynamic_events.csv", low_memory=False)
    phases = pd.read_csv(d / f"{match_id}_phases_of_play.csv")
    return Match(match_id, meta, home, away, float(meta["pitch_length"]), team_of, is_gk, frame0,
                 period, group, carrier, ball, pids, xy, events, phases)
