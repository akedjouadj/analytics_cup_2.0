"""The baseline and the pressing metrics, measured on one opponent possession phase.

Every metric is registered with a declared direction, fixed before any result was seen:
GOOD = +1 means "a higher value is better defending" (less danger conceded), GOOD = -1 the reverse.
Frame metrics receive a `Scene` (one tracking frame, defending team's goal at -x, i.e. the
attackers attack toward +x... see `Scene`) and return a float; the phase value is their mean
over the first WINDOW_S seconds of the phase.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError, cKDTree

FPS = 10
WINDOW_S = 2.0
LAG = 5  # frames used for velocities (0.5 s)

REGISTRY: dict[str, dict] = {}


def metric(name, good, label, source, kind="frame"):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "good": good, "label": label, "source": source, "kind": kind}
        return fn
    return deco


@dataclass
class Scene:
    """One frame, rotated so the DEFENDING team's goal is at x = -L/2 (attack toward the goal is -x)."""
    d_out: np.ndarray       # (nd, 2) defending outfield players
    a_out: np.ndarray       # (na, 2) attacking outfield players
    d_all: np.ndarray       # defending incl. GK
    a_all: np.ndarray       # attacking incl. GK
    d_vel: np.ndarray       # (len(d_all), 2) velocities, NaN if unknown
    a_vel: np.ndarray
    carrier: np.ndarray     # (2,) ball carrier position (nearest attacker to the ball if unknown)
    half_length: float


# ------------------------------------------------------------------ baseline
@metric("B0", good=-1, label="Hungarian marking distance (baseline)", source="this work")
def hungarian_distance(s: Scene) -> float:
    if len(s.d_out) == 0 or len(s.a_out) == 0:
        return np.nan
    cost = np.linalg.norm(s.d_out[:, None, :] - s.a_out[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean())


# ------------------------------------------------------------------ in-situ tracking metrics
def _dist_to_carrier(s: Scene):
    return np.linalg.norm(s.d_all - s.carrier, axis=1)


@metric("M1", good=-1, label="Nearest-defender distance to carrier", source="trivial")
def nearest_defender(s: Scene) -> float:
    return float(_dist_to_carrier(s).min())


@metric("M2", good=+1, label="Defenders within 5 m of carrier", source="kloppy pressing recipe")
def pressers_5m(s: Scene) -> float:
    return float((_dist_to_carrier(s) < 5.0).sum())


@metric("M3", good=+1, label="Closing speed of 2 nearest defenders", source="kloppy pressing recipe")
def closing_speed(s: Scene) -> float:
    rel = s.carrier - s.d_all
    dist = np.linalg.norm(rel, axis=1)
    near = np.argsort(dist)[:2]
    unit = rel[near] / np.maximum(dist[near, None], 1e-6)
    v = np.nansum(s.d_vel[near] * unit, axis=1)   # speed toward the carrier
    return float(np.nanmean(v))


@metric("M4", good=-1, label="Defensive block area (convex hull)", source="Frencken et al. 2011; Moura et al. 2012")
def hull_area(s: Scene) -> float:
    if len(s.d_out) < 3:
        return np.nan
    try:
        return float(ConvexHull(s.d_out).volume)
    except QhullError:
        return np.nan


@metric("M5", good=+1, label="Pressure on carrier (pressure zone)", source="Andrienko et al. 2017")
def andrienko_pressure(s: Scene) -> float:
    goal = np.array([-s.half_length, 0.0])          # the goal the carrier attacks
    to_goal = goal - s.carrier
    to_def = s.d_all - s.carrier
    d = np.linalg.norm(to_def, axis=1)
    cos = (to_def @ to_goal) / np.maximum(d * np.linalg.norm(to_goal), 1e-6)
    z = (1 + cos) / 2
    d_front, d_back = 9.0, 3.0
    L = d_back + (d_front - d_back) * (z ** 3 + 0.3 * z) / 1.3
    p = np.where(d < L, (1 - d / L) ** 1.75 * 100, 0.0)
    return float(p.sum())


@metric("M6", good=+1, label="Pressing Intensity (time-to-intercept)", source="Bekkers 2024")
def pressing_intensity(s: Scene) -> float:
    reaction, vmax, sigma, threshold = 0.7, 5.0, 0.45, 1.5
    v = np.nan_to_num(s.d_vel)
    start = s.d_all + v * reaction
    tti = reaction + np.linalg.norm(start[:, None, :] - s.a_all[None, :, :], axis=2) / vmax
    p = 1.0 / (1.0 + np.exp(-np.pi / (np.sqrt(3) * sigma) * (threshold - tti)))
    return float(p.max(axis=0).mean())


_GRID = None


@metric("M7", good=+1, label="Space control of own half", source="Taki & Hasegawa 2000; Fernandez & Bornn 2018")
def space_control(s: Scene) -> float:
    global _GRID
    if _GRID is None or _GRID[0] != s.half_length:
        xs = np.arange(-s.half_length + 1, 0, 2.0)
        ys = np.arange(-33, 34, 2.0)
        gx, gy = np.meshgrid(xs, ys)
        _GRID = (s.half_length, np.c_[gx.ravel(), gy.ravel()])
    pts = np.vstack([s.d_all, s.a_all])
    _, idx = cKDTree(pts).query(_GRID[1])
    return float((idx < len(s.d_all)).mean())


# ------------------------------------------------------------------ in-situ event metrics
# kind="phase": fn(phase_row, window_events, phase_events) -> float
ENGAGE = {"pressing", "pressure", "counter_press"}


@metric("M8", good=+1, label="Pressing engagements in window", source="SkillCorner dynamic events", kind="phase")
def engagements(ph, win, allev):
    e = win[(win.event_type == "on_ball_engagement") & win.event_subtype.isin(ENGAGE)]
    return float(len(e))


@metric("M9", good=+1, label="Overall pressure on first possession", source="SkillCorner dynamic events", kind="phase")
def overall_pressure(ph, win, allev):
    pp = allev[allev.event_type == "player_possession"]
    return float(pp.overall_pressure_start_id.iloc[0]) if len(pp) and pp.overall_pressure_start_id.notna().iloc[0] else np.nan


@metric("M10", good=+1, label="xLoss of first engagement", source="SkillCorner dynamic events", kind="phase")
def xloss(ph, win, allev):
    e = win[win.event_type == "on_ball_engagement"]
    if len(e) == 0:
        return 0.0
    v = e.xloss_player_possession_start.iloc[0]
    return float(v) if v == v else 0.0


@metric("M11", good=+1, label="Defensive line height", source="SkillCorner dynamic events", kind="phase")
def line_height(ph, win, allev):
    v = allev.last_defensive_line_height_start.dropna()
    return float(v.iloc[0]) if len(v) else np.nan


@metric("M12", good=-1, label="Block length x width (phases file)", source="SkillCorner phases of play", kind="phase")
def block_rect(ph, win, allev):
    return float(ph.team_out_of_possession_width_start * ph.team_out_of_possession_length_start)


@metric("L0", good=-1, label="Ball location: phase start x (toward the defended goal)", source="phases of play; added after B0 failed", kind="phase")
def ball_location(ph, win, allev):
    return float(ph.x_start)


# ------------------------------------------------------------------ team-style KPIs
# kind="team": computed per (match, defending team) in features.team_style
STYLE = {
    "S1": {"good": -1, "label": "PPDA (team-match)", "source": "Trainor 2014"},
    "S2": {"good": +1, "label": "Pressing chains per opp. minute (team-match)", "source": "SkillCorner dynamic events"},
    "S3": {"good": -1, "label": "Baseline averaged per team-match", "source": "this work"},
}
