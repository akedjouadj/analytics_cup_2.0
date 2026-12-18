"""Build the phase table: one row per opponent possession phase, with targets and every metric."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Match, load, MATCH_IDS
from .metrics import FPS, LAG, REGISTRY, WINDOW_S, Scene

EXCLUDED_PHASES = {"defending_set_play"}


def _truthy(v) -> int:
    return int(str(v) == "True")


def _roles(m: Match):
    if not hasattr(m, "_roles"):
        m._roles = (np.array([m.team_of.get(int(p), 0) for p in m.pids]),
                    np.array([m.is_gk.get(int(p), False) for p in m.pids]))
    return m._roles


def scene(m: Match, r: int, defending: int, attacking: int, sign: int) -> Scene | None:
    """Frame row r as a Scene, rotated so the defending goal is at -x."""
    pos = m.xy[r]
    ok = ~np.isnan(pos[:, 0])
    if r - LAG >= 0:
        prev = m.xy[r - LAG]
    else:
        prev = np.full_like(pos, np.nan)
    rot = -sign                                    # sign=+1 (goal at +x) -> flip
    P = pos * rot
    V = (pos - prev) / (LAG / FPS) * rot
    team, gk = _roles(m)
    d_all_m = ok & (team == defending)
    a_all_m = ok & (team == attacking)
    if d_all_m.sum() < 7 or a_all_m.sum() < 7:
        return None
    ball = m.ball[r] * rot
    cid = int(m.carrier[r])
    if cid and cid in m.team_of and m.team_of[cid] == attacking:
        c = P[np.flatnonzero(m.pids == cid)[0]]
        if np.isnan(c[0]):
            cid = 0
    if not cid or not (cid in m.team_of and m.team_of[cid] == attacking):
        if np.isnan(ball[0]):
            return None
        a = P[a_all_m]
        c = a[np.argmin(np.linalg.norm(a - ball, axis=1))]
    return Scene(
        d_out=P[d_all_m & ~gk], a_out=P[a_all_m & ~gk], d_all=P[d_all_m], a_all=P[a_all_m],
        d_vel=V[d_all_m], a_vel=V[a_all_m], carrier=c, half_length=m.pitch_length / 2,
    )


def match_phases(m: Match) -> pd.DataFrame:
    ev = m.events
    pp = ev[ev.event_type == "player_possession"]
    frame_metrics = {k: v for k, v in REGISTRY.items() if v["kind"] == "frame"}
    phase_metrics = {k: v for k, v in REGISTRY.items() if v["kind"] == "phase"}
    rows = []
    for ph in m.phases.itertuples(index=False):
        if ph.team_out_of_possession_phase_type in EXCLUDED_PHASES:
            continue
        att = int(ph.team_in_possession_id)
        dfn = m.away_id if att == m.home_id else m.home_id
        fs, fe = int(ph.frame_start), int(ph.frame_end)
        we = min(fe, fs + int(WINDOW_S * FPS))
        period = int(ph.period)
        sign = m.own_goal_sign(dfn, period)
        row = {
            "match_id": m.match_id, "phase_index": ph.index, "period": period,
            "defending_team": dfn, "attacking_team": att,
            "stratum": ph.team_out_of_possession_phase_type,
            "duration": ph.duration,
            "third": ph.third_start,
            "Y1_shot": _truthy(ph.team_possession_lead_to_shot),
            "Y4_goal": _truthy(ph.team_possession_lead_to_goal),
        }
        inphase = pp[(pp.frame_start >= fs) & (pp.frame_start <= fe) & (pp.team_id == att)]
        epv = inphase[["possession_epv_for_start", "possession_epv_for_end"]].max(axis=1)
        row["Y2_epv"] = float(epv.max()) if epv.notna().any() else np.nan
        xt = inphase.player_targeted_xthreat
        row["Y3_xthreat"] = float(xt.max()) if xt.notna().any() else (0.0 if len(inphase) else np.nan)
        # frame metrics, mean over the window
        vals = {k: [] for k in frame_metrics}
        for f in range(fs, we + 1):
            r = m.row(f)
            if r < 0 or r >= len(m.period) or m.period[r] == 0:
                continue
            s = scene(m, r, dfn, att, sign)
            if s is None:
                continue
            for k, spec in frame_metrics.items():
                vals[k].append(spec["fn"](s))
        for k, v in vals.items():
            v = np.asarray(v, dtype=float)
            row[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        win = ev[(ev.frame_start >= fs) & (ev.frame_start <= we)]
        allev = ev[(ev.frame_start >= fs) & (ev.frame_start <= fe)]
        for k, spec in phase_metrics.items():
            row[k] = spec["fn"](ph, win, allev)
        rows.append(row)
    return pd.DataFrame(rows)


def team_style(m: Match, phases: pd.DataFrame) -> pd.DataFrame:
    """S1 PPDA, S2 pressing chains per opponent-possession minute, S3 mean baseline: per defending team."""
    ev = m.events
    L = m.pitch_length
    out = []
    for dfn, att in ((m.home_id, m.away_id), (m.away_id, m.home_id)):
        # opponent passes in its own 60% (event coordinates: the opponent attacks +x)
        passes = ev[(ev.event_type == "player_possession") & (ev.team_id == att) & (ev.end_type == "pass")
                    & (ev.x_start < 0.1 * L)]
        # defensive actions in the pressing team's attacking 60% (coordinates: the presser attacks +x)
        actions = ev[(ev.event_type == "on_ball_engagement") & (ev.team_id == dfn) & (ev.x_start > -0.1 * L)
                     & ev.end_type.isin(["direct_regain", "indirect_regain", "direct_disruption",
                                         "indirect_disruption", "foul_committed"])]
        ppda = len(passes) / max(len(actions), 1)
        key = "home_team_playing_time" if dfn == m.home_id else "away_team_playing_time"
        otip = m.meta[key]["minutes_otip"]
        chains = ev[(ev.event_type == "on_ball_engagement") & (ev.team_id == dfn)
                    & (ev.pressing_chain.astype(str) == "True")].pressing_chain_index.nunique()
        b0 = phases.loc[phases.defending_team == dfn, "B0"].mean()
        out.append({"match_id": m.match_id, "defending_team": dfn, "S1": ppda,
                    "S2": chains / otip, "S3": b0})
    return pd.DataFrame(out)


def one_match(mid: int) -> pd.DataFrame:
    import warnings
    warnings.simplefilter("ignore")
    m = load(mid)
    ph = match_phases(m)
    st = team_style(m, ph)
    print(f"  match {mid}: {len(ph)} phases")
    return ph.merge(st, on=["match_id", "defending_team"], how="left")


def build(match_ids=MATCH_IDS, workers: int | None = None) -> pd.DataFrame:
    """Phase table for all matches (downloads first, then features in parallel processes)."""
    from concurrent.futures import ProcessPoolExecutor
    from .data import download
    for mid in match_ids:
        download(mid)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tables = list(ex.map(one_match, match_ids))
    return pd.concat(tables, ignore_index=True)
