"""Outlier rules and player bands, ported from the Outlier Lab artifact.

Rules (fences are worked out per comparison group, e.g. one player at one MD code):
  none  every session stays in
  sd    outside mean ± k SD
  iqr   outside Q1 − k·IQR … Q3 + k·IQR          (Outlier Lab default: 1.5, per player, each metric)
  pct   outside median ± k%
  trim  outside the k-th … (100−k)-th percentile
  mad   outside median ± k · 1.4826 · MAD         (robust z, from the original Hampel/MAD option)

Principles carried over from the lab:
  - Scope first: modified / return-to-play sessions are left out by their flag, not by a statistic.
  - No rule runs on fewer than `min_sample` sessions (default 8).
  - The week you are reporting on is never judged; the band exists to judge it.
  - Mark first, remove second.
Bands: mean ± SD of the kept sessions, from the whole season, the last N, or blended with the
squad's band scaled to the player's level (weight on own data = n / (n + 8)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schedule import order_md

MIN_SAMPLE = 8
K0 = 8
RECENT = 10

RULES: dict[str, dict] = {
    "none": {"name": "No rule", "short": "No rule",
             "hint": "Every session stays in. This is what a raw mean ± SD sheet shows."},
    "sd": {"name": "Beyond k SD", "short": "SD", "min": 1.5, "max": 4.0, "step": 0.1, "default": 2.0,
           "fmt": lambda k: f"{k:.1f} SD", "label": lambda k: f"Beyond {k:.1f} SD",
           "hint": "Outlier = further than k standard deviations from the mean. The outlier widens the SD it is judged by, "
                   "and on bell-shaped data about 5% always fall outside 2 SD."},
    "iqr": {"name": "Box-plot (IQR)", "short": "IQR", "min": 1.0, "max": 3.0, "step": 0.1, "default": 1.5,
            "fmt": lambda k: f"{k:.1f} × IQR", "label": lambda k: f"Box-plot {k:.1f} × IQR",
            "hint": "Outlier = below Q1 − k × IQR or above Q3 + k × IQR, where Q1 to Q3 is the middle half of the column. "
                    "One extreme session barely moves the fences. 1.5 is the standard box-plot whisker."},
    "pct": {"name": "Median ± %", "short": "Median ±%", "min": 20.0, "max": 150.0, "step": 5.0, "default": 50.0,
            "fmt": lambda k: f"± {k:.0f}%", "label": lambda k: f"Median ± {k:.0f}%",
            "hint": "Outlier = more than k% above or below the median. Breaks on small numbers: an MD-2 sprint median of "
                    "about 15 m makes ± 50% a 7 to 22 m window."},
    "trim": {"name": "Percentile trim", "short": "Trim", "min": 1.0, "max": 20.0, "step": 1.0, "default": 5.0,
             "fmt": lambda k: f"P{k:.0f} to P{100 - k:.0f}", "label": lambda k: f"Trim P{k:.0f}–P{100 - k:.0f}",
             "hint": "Outlier = in the bottom or top k% of the column. Always removes about 2k% of every column, whether "
                     "anything odd happened or not."},
    "mad": {"name": "Robust z (MAD)", "short": "MAD", "min": 2.0, "max": 6.0, "step": 0.5, "default": 3.5,
            "fmt": lambda k: f"{k:.1f} robust z", "label": lambda k: f"Robust z {k:.1f}",
            "hint": "Outlier = further than k robust SDs from the median, where robust SD = 1.4826 × median absolute "
                    "deviation. Like the box-plot rule, a single wild value hardly moves it."},
}

COMPARE = [("none", 0.0), ("sd", 2.0), ("sd", 3.0), ("iqr", 1.5), ("iqr", 3.0), ("pct", 50.0), ("trim", 5.0), ("mad", 3.5)]

GROUPINGS = {
    "player_md": {"label": "Each player at each MD code", "keys": ["_player", "_md_label"]},
    "squad_md": {"label": "Whole squad at each MD code", "keys": ["_md_label"]},
    "player": {"label": "Each player, all days together", "keys": ["_player"]},
}


def rule_label(rule: str, k: float) -> str:
    return RULES[rule]["name"] if rule == "none" else RULES[rule]["label"](k)


def fences(values: np.ndarray, rule: str, k: float, min_sample: int = MIN_SAMPLE) -> tuple[float, float] | None:
    """Lower and upper cut-off for one group, or None when no rule can run."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if rule == "none" or len(v) < min_sample:
        return None
    if rule == "sd":
        m, d = v.mean(), v.std(ddof=1)
        return m - k * d, m + k * d
    if rule == "iqr":
        q1, q3 = np.quantile(v, [0.25, 0.75])
        if q3 <= q1:
            return None
        return q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    if rule == "pct":
        md = np.median(v)
        return md * (1 - k / 100), md * (1 + k / 100)
    if rule == "trim":
        return float(np.quantile(v, k / 100)), float(np.quantile(v, 1 - k / 100))
    if rule == "mad":
        md = np.median(v)
        mad = np.median(np.abs(v - md)) * 1.4826
        if mad == 0:
            return None
        return md - k * mad, md + k * mad
    return None


@dataclass
class Settings:
    rule: str = "iqr"
    k: float = 1.5
    grouping: str = "player_md"
    min_sample: int = MIN_SAMPLE
    scope: str = "metric"          # "metric" = judge each metric; "td" = judge total distance only
    exclude_flagged: bool = True   # leave modified / RTP out by their flag
    exclude_gk: bool = True
    exclude_congested: bool = False
    md_codes: list[str] | None = None
    holdout_from: pd.Timestamp | None = None  # sessions on/after this date are "this week", never judged


@dataclass
class Result:
    flags: pd.DataFrame                  # bool per metric: out under the rule
    lo: pd.DataFrame                     # cut-offs for the row's group
    hi: pd.DataFrame
    few: pd.DataFrame                    # bool per metric: group too small for a rule
    pool: pd.Series                      # rows that were judged
    excluded: pd.Series                  # modified / RTP rows left out by flag
    current: pd.Series                   # reporting-week rows (shown, never judged)
    settings: Settings
    metrics: list[str] = field(default_factory=list)

    @property
    def any_out(self) -> pd.Series:
        return self.flags.any(axis=1) if len(self.metrics) else pd.Series(False, index=self.pool.index)

    def out_on(self) -> pd.Series:
        cols = self.flags.columns
        return self.flags.apply(lambda r: [c for c in cols if r[c]], axis=1)


def in_scope(df: pd.DataFrame, s: Settings) -> pd.Series:
    """Rows that belong in a band at all (before any statistic)."""
    keys = GROUPINGS[s.grouping]["keys"]
    m = pd.Series(True, index=df.index)
    for k in keys:
        m &= df[k].notna()
    if "_md_label" in keys or s.md_codes is not None:
        if s.md_codes is not None:
            m &= df["_md_label"].isin(s.md_codes)
    if s.exclude_gk:
        m &= ~df["_is_gk"].fillna(False).astype(bool)
    if s.exclude_congested:
        m &= ~df["_congested"].fillna(False).astype(bool)
    return m


def detect(df: pd.DataFrame, metrics: list[str], s: Settings, td_metric: str | None = None,
           eligible: pd.Series | None = None) -> Result:
    idx = df.index
    scope = in_scope(df, s)
    if eligible is not None:
        scope &= eligible.reindex(idx, fill_value=False)
    flagged_status = df["_status"].isin(["modified", "rtp"]).fillna(False)
    current = pd.Series(False, index=idx)
    if s.holdout_from is not None:
        current = (df["_date"] >= s.holdout_from).fillna(False)
    excluded = scope & flagged_status & ~current if s.exclude_flagged else pd.Series(False, index=idx)
    pool = scope & ~excluded & ~current

    flags = pd.DataFrame(False, index=idx, columns=metrics)
    lo = pd.DataFrame(np.nan, index=idx, columns=metrics)
    hi = pd.DataFrame(np.nan, index=idx, columns=metrics)
    few = pd.DataFrame(False, index=idx, columns=metrics)
    keys = GROUPINGS[s.grouping]["keys"]
    sub = df[pool]

    judge = metrics if s.scope == "metric" or td_metric is None else [td_metric]
    if len(sub):
        key_index = pd.MultiIndex.from_frame(sub[keys]) if len(keys) > 1 else pd.Index(sub[keys[0]])
        for col in judge:
            grp = sub.groupby(keys, dropna=True)[col]
            f = grp.agg(lambda v: fences(v.values, s.rule, s.k, s.min_sample))
            counts = grp.count()
            lo_v = f.map(lambda t: t[0] if t else np.nan).reindex(key_index).to_numpy(dtype=float)
            hi_v = f.map(lambda t: t[1] if t else np.nan).reindex(key_index).to_numpy(dtype=float)
            few_v = (counts < s.min_sample).reindex(key_index).fillna(False).to_numpy(dtype=bool)
            lo.loc[sub.index, col] = lo_v
            hi.loc[sub.index, col] = hi_v
            if s.rule != "none":
                few.loc[sub.index, col] = few_v
            v = sub[col].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                out = (v < lo_v) | (v > hi_v)
            flags.loc[sub.index, col] = out & ~np.isnan(v)

    if s.scope == "td" and td_metric is not None:
        session_out = flags[td_metric]
        for col in metrics:
            flags[col] = session_out & df[col].notna()
            if col != td_metric:
                few[col] = few[td_metric]

    return Result(flags, lo, hi, few, pool, excluded, current, s, metrics)


# ---------------------------------------------------------------------------- squad series

def squad_series(df: pd.DataFrame, res: Result, metrics: list[str], min_players: int | None = None) -> pd.DataFrame:
    """One row per session date: the mean of players who trained in full (kept, not modified/RTP)."""
    base = df[(res.pool | res.current) & df["_date"].notna() & df["_md_label"].notna()]
    if base.empty:
        return pd.DataFrame(columns=["_date", "_md_label", "_n", *metrics])
    n_players = base["_player"].nunique()
    if min_players is None:
        min_players = max(1, min(7, int(np.ceil(0.5 * n_players))))
    g = base.groupby(["_date", "_md_label"])
    sq = g[metrics].mean()
    sq["_n"] = g["_player"].nunique()
    sq = sq[sq["_n"] >= min_players].reset_index()
    sq["_player"] = "Squad mean"
    sq["_status"] = "full"
    sq["_is_gk"] = False
    sq["_congested"] = False
    if res.settings.holdout_from is not None:
        sq["_current"] = sq["_date"] >= res.settings.holdout_from
    else:
        sq["_current"] = False
    return sq


def detect_squad(df: pd.DataFrame, res: Result, metrics: list[str], td_metric: str | None) -> tuple[pd.DataFrame, Result]:
    sq = squad_series(df, res, metrics)
    s = Settings(**{**res.settings.__dict__, "grouping": "squad_md", "exclude_flagged": False, "exclude_gk": False})
    return sq, detect(sq, metrics, s, td_metric)


# ---------------------------------------------------------------------------- bands

def _band(values: pd.Series) -> tuple[float, float]:
    v = values.dropna()
    if v.empty:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan


def level_ratio(df: pd.DataFrame, res: Result, sq: pd.DataFrame, player: str, metric: str) -> float:
    """Player's typical level relative to the squad on the same day (median ratio of kept sessions)."""
    mine = df[(df["_player"] == player) & res.pool & ~res.flags[metric] & df[metric].notna()]
    if mine.empty or sq.empty:
        return 1.0
    sqm = sq.set_index("_date")[metric]
    ratios = []
    for d, v in zip(mine["_date"], mine[metric]):
        q = sqm.get(d)
        if q is not None and not isinstance(q, pd.Series) and pd.notna(q) and q > 0:
            ratios.append(v / q)
    return float(np.median(ratios)) if ratios else 1.0


def player_bands(df: pd.DataFrame, res: Result, metric: str, player: str, md_codes: list[str],
                 src: str = "own", sq: pd.DataFrame | None = None, sq_res: Result | None = None,
                 recent_n: int = RECENT, k0: int = K0) -> pd.DataFrame:
    """Per MD code: sessions used, points out, band before and after the rule (and the squad band)."""
    rows = []
    is_squad = player == "Squad mean"
    if is_squad:
        data, r = sq, sq_res
        sel = pd.Series(True, index=data.index)
    else:
        data, r = df, res
        sel = df["_player"] == player
    ratio = level_ratio(df, res, sq, player, metric) if (not is_squad and sq is not None) else 1.0
    for md in md_codes:
        cell = sel & (data["_md_label"] == md)
        pool = cell & r.pool & data[metric].notna()
        out = pool & r.flags[metric]
        kept = pool & ~out
        bm, bs = _band(data.loc[pool, metric])
        used = data.loc[kept]
        if not is_squad and src == "recent":
            used = used.sort_values("_date").tail(recent_n)
        am, as_ = _band(used[metric])
        weight = 1.0
        sqm, sqs = np.nan, np.nan
        if sq_res is not None and sq is not None and not sq.empty:
            sc = (sq["_md_label"] == md) & sq_res.pool & ~sq_res.flags[metric] & sq[metric].notna()
            sqm, sqs = _band(sq.loc[sc, metric])
        if not is_squad and src == "blend" and not np.isnan(sqm):
            n = int(kept.sum())
            weight = n / (n + k0)
            sm, ss = sqm * ratio, (0 if np.isnan(sqs) else sqs) * ratio
            pm = sm if np.isnan(am) else am
            ps = ss if np.isnan(as_) else as_
            am = weight * pm + (1 - weight) * sm
            as_ = float(np.sqrt(weight * ps * ps + (1 - weight) * ss * ss))
        fence_lo = r.lo.loc[pool, metric]
        fence_hi = r.hi.loc[pool, metric]
        rows.append({
            "md": md,
            "n_pool": int(pool.sum()),
            "n_out": int(out.sum()),
            "n_kept": int(kept.sum()),
            "before_mean": bm, "before_sd": bs,
            "after_mean": am, "after_sd": as_,
            "weight": weight,
            "few": bool(r.few.loc[pool, metric].any()) if pool.any() else False,
            "fence_lo": float(fence_lo.dropna().iloc[0]) if fence_lo.notna().any() else np.nan,
            "fence_hi": float(fence_hi.dropna().iloc[0]) if fence_hi.notna().any() else np.nan,
            "squad_mean": sqm * (1 if is_squad else ratio) if not np.isnan(sqm) else np.nan,
            "squad_sd": sqs * (1 if is_squad else ratio) if not np.isnan(sqs) else np.nan,
            "squad_raw_mean": sqm, "squad_raw_sd": sqs,
        })
    return pd.DataFrame(rows)


def bands_table(df: pd.DataFrame, res: Result, metric: str, md_codes: list[str], src: str,
                sq: pd.DataFrame, sq_res: Result) -> pd.DataFrame:
    """Mean ± SD for every player (and the squad) at every MD code, as text for display."""
    players = ["Squad mean"] + sorted(df.loc[res.pool, "_player"].dropna().unique().tolist())
    out = []
    for p in players:
        b = player_bands(df, res, metric, p, md_codes, src, sq, sq_res)
        row = {"Player": p}
        cvs = []
        for _, x in b.iterrows():
            if np.isnan(x["after_mean"]):
                row[x["md"]] = "—"
                continue
            sd = "–" if np.isnan(x["after_sd"]) else f"{x['after_sd']:,.0f}"
            note = f"n {x['n_kept']}" + (f", {x['n_out']} out" if x["n_out"] else "") + (" · too few" if x["few"] else "")
            row[x["md"]] = f"{x['after_mean']:,.0f} ± {sd}  ({note})"
            if not np.isnan(x["after_sd"]) and x["after_mean"]:
                cvs.append(x["after_sd"] / x["after_mean"])
        row["Spread (CV)"] = f"{100 * np.mean(cvs):.0f}%" if cvs else "–"
        out.append(row)
    return pd.DataFrame(out)


def available_md(df: pd.DataFrame) -> list[str]:
    return order_md(df["_md_label"].dropna().unique())
