"""Data-quality checks: what data you have, how much needs cleaning, and what.

Every check returns an Issue with the rows it touches, why it matters and a suggested fix.
Fixes are suggestions. Nothing is removed until the user applies a cleaning plan.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .mapping import MetricSpec
from .prepare import Prepared
from .schedule import order_md

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
SEVERITY_LABEL = {"critical": "Critical", "high": "High", "medium": "Medium", "low": "Low"}

# What the user can do with an issue's rows.
FIX_LABEL = {
    "drop_row": "Drop the rows",
    "null_values": "Blank the bad values",
    "null_speed": "Blank speed metrics (HSR, sprint, max speed)",
    "flag": "Keep, flag for review",
}

DEFAULT_THRESHOLDS = {
    "hdop_max": 2.0,
    "sats_min": 6,
    "loss_max": 5.0,
    "fix_min": 90.0,
    "dur_min": 5.0,
    "dur_max": 240.0,
    "mpm_min": 10.0,
    "mpm_max": 220.0,
    "low_speed_kmh": 10.0,
}


@dataclass
class Issue:
    key: str
    category: str
    title: str
    severity: str
    rows: pd.Series
    columns: list[str]
    why: str
    action: str
    fixes: list[str]
    default_fix: str
    cells: dict[str, pd.Series] = field(default_factory=dict)  # column -> mask of bad cells
    detail: str = ""

    @property
    def n(self) -> int:
        return int(self.rows.sum())


def _mask(df, values=False) -> pd.Series:
    return pd.Series(values, index=df.index, dtype=bool)


def _kind_col(specs: list[MetricSpec], kind: str) -> MetricSpec | None:
    for s in specs:
        if s.kind == kind:
            return s
    return None


def run_checks(p: Prepared, specs: list[MetricSpec], thresholds: dict | None = None,
               min_sample: int = 8, today: pd.Timestamp | None = None) -> list[Issue]:
    T = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    df = p.df
    issues: list[Issue] = []
    today = (today or pd.Timestamp.today()).normalize()
    orig = p.original_columns

    def add(**kw):
        issue = Issue(**kw)
        issue.rows = issue.rows.fillna(False).astype(bool)
        if issue.n:
            issues.append(issue)

    # ---------------------------------------------------------------- completeness
    empty = df[orig].isna().all(axis=1)
    add(key="empty_rows", category="Completeness", title="Empty rows", severity="high", rows=empty,
        columns=[], why="Rows with nothing in them, usually spacer lines or a broken export.",
        action="Drop them.", fixes=["drop_row", "flag"], default_fix="drop_row")

    no_player = df["_player"].isna() & ~empty
    add(key="no_player", category="Completeness", title="Missing player", severity="critical", rows=no_player,
        columns=[], why="A session that cannot be tied to a player cannot be banded or compared.",
        action="Drop them, or fill the player in the source file and re-upload.",
        fixes=["drop_row", "flag"], default_fix="drop_row")

    if p.date_format is not None:
        no_date = df["_date"].isna() & ~empty
        n_bad = int((p.date_bad & ~empty).sum())
        add(key="no_date", category="Completeness", title="Missing or unreadable date", severity="high", rows=no_date,
            columns=[], why="Without a date the session has no MD code and cannot go on a timeline.",
            action="Drop them, or correct the date in the source.", fixes=["drop_row", "flag"], default_fix="drop_row",
            detail=f"{n_bad} written in a format that could not be read; the rest are blank. Dates were read as {p.date_format}.")
        future = df["_date"] > today
        add(key="future_date", category="Validity", title="Date in the future", severity="medium", rows=future,
            columns=[], why="Usually a typo in the year or day/month swapped.",
            action="Check and correct the date.", fixes=["flag", "drop_row"], default_fix="flag")

    miss_any = _mask(df)
    miss_cells, miss_counts = {}, []
    for s in specs:
        mm = p.raw_missing[s.column] & ~empty
        if mm.any():
            miss_cells[s.column] = mm
            miss_any |= mm
            miss_counts.append(f"{s.label} {int(mm.sum())}")
    add(key="missing_metric", category="Completeness", title="Blank metric values", severity="medium", rows=miss_any,
        columns=list(miss_cells), cells=miss_cells,
        why="Blanks lower the session count behind a band. They are left blank, never filled with a guess.",
        action="Leave blank. Check whether the unit was worn if a whole session is blank.",
        fixes=["flag", "drop_row"], default_fix="flag", detail=", ".join(miss_counts))

    # ---------------------------------------------------------------- text in number columns
    ph_any, ph_cells, ph_counts = _mask(df), {}, []
    bad_any, bad_cells, bad_counts = _mask(df), {}, []
    for s in specs:
        ph = p.placeholders[s.column]
        if ph.any():
            ph_cells[s.column] = ph
            ph_any |= ph
            ph_counts.append(f"{s.label} {int(ph.sum())}")
        bad = p.unparseable[s.column]
        if bad.any():
            bad_cells[s.column] = bad
            bad_any |= bad
            bad_counts.append(f"{s.label} {int(bad.sum())}")
    add(key="placeholder_text", category="Validity", title="Placeholder text instead of a number", severity="low",
        rows=ph_any, columns=list(ph_cells), cells=ph_cells,
        why="Entries such as N/A, '-' or 'null' in a number column. They are read as blank.",
        action="Nothing to do; they are already treated as blank.", fixes=["null_values", "flag"],
        default_fix="null_values", detail=", ".join(ph_counts))
    add(key="unreadable_number", category="Validity", title="Text that is not a number", severity="medium",
        rows=bad_any, columns=list(bad_cells), cells=bad_cells,
        why="Values in a number column that could not be read, for example '7.2.1' or 'approx 500'.",
        action="Blank them, or correct them in the source.", fixes=["null_values", "drop_row", "flag"],
        default_fix="null_values", detail=", ".join(bad_counts))

    # ---------------------------------------------------------------- impossible values
    neg_any, neg_cells, neg_counts = _mask(df), {}, []
    hi_any, hi_cells, hi_counts = _mask(df), {}, []
    for s in specs:
        v = df[s.column]
        lo = s.lo if s.lo is not None else 0
        neg = v < lo
        if neg.any():
            neg_cells[s.column] = neg
            neg_any |= neg
            neg_counts.append(f"{s.label} {int(neg.sum())}")
        if s.hi is not None:
            hi = v > s.hi
            if hi.any():
                hi_cells[s.column] = hi
                hi_any |= hi
                hi_counts.append(f"{s.label} {int(hi.sum())} (> {s.hi:g} {s.unit})")
    add(key="negative", category="Validity", title="Negative values", severity="critical", rows=neg_any,
        columns=list(neg_cells), cells=neg_cells,
        why="Distances, counts and speeds cannot be below zero. Usually a processing or export error.",
        action="Blank the values.", fixes=["null_values", "drop_row", "flag"], default_fix="null_values",
        detail=", ".join(neg_counts))
    add(key="above_max", category="Validity", title="Above the plausible maximum", severity="high", rows=hi_any,
        columns=list(hi_cells), cells=hi_cells,
        why="Higher than a player can produce in one session. Typical of a faulty unit, a satellite jump "
            "or a duplicated drill. Limits are illustrative and editable below.",
        action="Blank the values.", fixes=["null_values", "drop_row", "flag"], default_fix="null_values",
        detail="; ".join(hi_counts))

    td = _kind_col(specs, "total_distance")
    hsr = _kind_col(specs, "hsr")
    spr = _kind_col(specs, "sprint")
    vmax = _kind_col(specs, "max_speed")

    if td is not None:
        zero = df[td.column] == 0
        add(key="zero_distance", category="Validity", title="Zero total distance", severity="high", rows=zero,
            columns=[td.column], why="A logged session with no distance: the unit was not worn, not switched on, or the "
            "player did not take part.", action="Drop the rows.", fixes=["drop_row", "flag"], default_fix="drop_row")

    if vmax is not None and td is not None:
        low_thr = T["low_speed_kmh"] / 3.6 if vmax.unit == "m/s" else T["low_speed_kmh"]
        td_m = df[td.column] * (1000 if td.unit == "km" else 1)
        slow = (df[vmax.column] < low_thr) & (td_m > 1000)
        add(key="low_max_speed", category="Validity", title="Max speed too low for the distance covered",
            severity="high", rows=slow, columns=[vmax.column], cells={vmax.column: slow},
            why=f"More than 1 km covered but a top speed under {T['low_speed_kmh']:g} km/h. The speed channel "
                "probably failed while distance kept counting.",
            action="Blank max speed.", fixes=["null_values", "flag"], default_fix="null_values")

    # ---------------------------------------------------------------- cross-metric consistency
    if hsr is not None and td is not None and hsr.unit == td.unit:
        bad = df[hsr.column] > df[td.column]
        add(key="hsr_gt_td", category="Consistency", title="HSR distance larger than total distance", severity="critical",
            rows=bad, columns=[hsr.column, td.column], cells={hsr.column: bad},
            why="High-speed running is part of total distance, so it can never be larger.",
            action="Blank HSR for these rows.", fixes=["null_values", "drop_row", "flag"], default_fix="null_values")
    if spr is not None and hsr is not None:
        bad = df[spr.column] > df[hsr.column]
        add(key="sprint_gt_hsr", category="Consistency", title="Sprint distance larger than HSR distance", severity="high",
            rows=bad, columns=[spr.column, hsr.column], cells={spr.column: bad},
            why="Sprinting is the fastest part of high-speed running, so sprint should not exceed HSR "
                "(check your zone definitions if this is everywhere).",
            action="Blank sprint for these rows.", fixes=["null_values", "flag"], default_fix="null_values")

    if r_has(df, "_duration"):
        dur = df["_duration"]
        bad = (dur < T["dur_min"]) | (dur > T["dur_max"])
        add(key="duration_odd", category="Validity", title="Implausible duration", severity="medium", rows=bad,
            columns=[], why=f"Sessions shorter than {T['dur_min']:g} or longer than {T['dur_max']:g} minutes are usually "
            "a unit left recording or a wrong unit (seconds).", action="Check the session.",
            fixes=["flag", "drop_row"], default_fix="flag")
        if td is not None:
            td_m = df[td.column] * (1000 if td.unit == "km" else 1)
            mpm = td_m / dur.where(dur > 0)
            bad = ((mpm < T["mpm_min"]) | (mpm > T["mpm_max"])) & (td_m > 0)
            add(key="mpm_odd", category="Consistency", title="Distance per minute out of range", severity="medium",
                rows=bad, columns=[td.column],
                why=f"Total distance ÷ duration outside {T['mpm_min']:g}–{T['mpm_max']:g} m/min: either the distance or "
                    "the duration is wrong.", action="Check distance and duration.", fixes=["flag", "drop_row"],
                default_fix="flag")

    # ---------------------------------------------------------------- duplicates
    exact = df[orig].duplicated(keep="first") & ~empty
    add(key="exact_duplicate", category="Uniqueness", title="Exact duplicate rows", severity="high", rows=exact,
        columns=[], why="The same row exported twice. It counts the session double in every band.",
        action="Drop the copies (the first is kept).", fixes=["drop_row", "flag"], default_fix="drop_row")

    key_cols = ["_player", "_date"]
    if df["_session_type"].notna().any():
        key_cols.append("_session_type")
    keyed = df[key_cols].notna().all(axis=1) & ~exact
    dup_key = df[keyed].duplicated(subset=key_cols, keep=False).reindex(df.index, fill_value=False)
    add(key="player_date_duplicate", category="Uniqueness", title="Same player, same day, more than one row",
        severity="medium", rows=dup_key, columns=[],
        why="Could be a genuine double session (AM/PM) or a duplicate export with slightly different numbers.",
        action="Review. Merge double sessions into one day total before banding.",
        fixes=["flag", "drop_row"], default_fix="flag")

    metric_cols = [s.column for s in specs]
    if len(metric_cols) >= 3:
        enough = df[metric_cols].notna().sum(axis=1) >= 3
        sub = df[enough & ~exact & df["_player"].notna()]
        copied = sub.duplicated(subset=["_player", *metric_cols], keep=False)
        diff_day = sub[copied].groupby(["_player", *metric_cols], dropna=False)["_date"].transform("nunique") > 1
        mask = pd.Series(False, index=df.index)
        mask.loc[diff_day[diff_day].index] = True
        add(key="copied_profile", category="Uniqueness", title="Identical numbers on different days", severity="medium",
            rows=mask, columns=metric_cols,
            why="Every metric matches another of the player's sessions to the decimal. Real sessions never repeat "
                "exactly, so one is probably a copied row.", action="Review and drop the copy.",
            fixes=["flag", "drop_row"], default_fix="flag")

    # ---------------------------------------------------------------- GPS signal quality
    sig = _mask(df)
    parts = []
    for col, label, test in [
        ("_hdop", "HDOP", lambda v: v > T["hdop_max"]),
        ("_sats", "satellites", lambda v: v < T["sats_min"]),
        ("_loss", "signal loss", lambda v: v > T["loss_max"]),
        ("_fix", "valid fix", lambda v: v < T["fix_min"]),
    ]:
        if r_has(df, col):
            bad = test(df[col]).fillna(False)
            if bad.any():
                parts.append(f"{label} {int(bad.sum())}")
            sig |= bad
    speed_cols = [s.column for s in specs if s.speed_based]
    add(key="poor_signal", category="Signal quality", title="Poor GPS signal", severity="medium", rows=sig,
        columns=speed_cols, cells={c: sig for c in speed_cols},
        why=f"HDOP above {T['hdop_max']:g}, fewer than {T['sats_min']:g} satellites, signal loss above "
            f"{T['loss_max']:g}% or valid fix below {T['fix_min']:g}%. Speed-based metrics (HSR, sprint, max speed) are "
            "the first to go wrong; total distance is more robust.",
        action="Review. Blank the speed metrics if the session looks off.",
        fixes=["flag", "null_speed", "drop_row"], default_fix="flag", detail=", ".join(parts))

    # ---------------------------------------------------------------- schedule
    if p.md_file_unparsed is not None:
        add(key="md_unreadable", category="Schedule", title="MD code that could not be read", severity="medium",
            rows=p.md_file_unparsed, columns=[], why="Labels such as 'Thursday' or 'Train 2' in the MD column.",
            action="Correct the label, or work MD codes out from the fixture dates.", fixes=["flag", "drop_row"],
            default_fix="flag")
    if p.has_file_md and p.has_schedule_md:
        both = df["_md_file"].notna() & df["_md_sched"].notna()
        bad = both & (df["_md_file"] != df["_md_sched"])
        add(key="md_disagree", category="Schedule", title="MD code in the file disagrees with the fixture list",
            severity="medium", rows=bad, columns=[],
            why="The label typed in the file does not match the days to the nearest match. Often a rescheduled "
                "game or a copy-paste from last week.", action="Review, then choose which source to trust above.",
            fixes=["flag"], default_fix="flag")
    no_md = df["_md_label"].isna() & df["_date"].notna()
    if p.has_file_md or p.has_schedule_md:
        add(key="no_md", category="Schedule", title="No MD code", severity="medium", rows=no_md, columns=[],
            why="These sessions cannot be placed in a training week, so they are left out of the bands.",
            action="Add the missing fixture dates or fill the MD column.", fixes=["flag", "drop_row"],
            default_fix="flag")
    if df["_session_type"].notna().any() and df["_md_label"].notna().any():
        st_low = df["_session_type"].astype("string").str.lower()
        says_match = st_low.str.contains("match|game", regex=True).fillna(False)
        bad = says_match & df["_md_label"].notna() & (df["_md_label"] != "MD")
        add(key="match_not_md", category="Schedule", title="Session type says match but MD code is not MD",
            severity="medium", rows=bad, columns=[],
            why="Either the session type or the MD code is wrong.", action="Review.", fixes=["flag"],
            default_fix="flag")

    # ---------------------------------------------------------------- coverage
    if df["_md_label"].notna().any():
        cell_n = df.groupby(["_player", "_md_label"], dropna=True)["_row"].transform("count")
        thin = (cell_n < min_sample) & df["_player"].notna() & df["_md_label"].notna() & ~df["_is_match"].fillna(False)
        add(key="thin_columns", category="Coverage", title=f"Player at an MD code with fewer than {min_sample} sessions",
            severity="low", rows=thin, columns=[],
            why="No outlier rule is reliable on a handful of points. These sessions are not judged one by one; use "
                "'Whole squad at each MD code' or 'Blend with squad' in the Outlier lab.",
            action="Nothing to delete. Pool with the squad or blend.", fixes=["flag"], default_fix="flag")

    issues.sort(key=lambda i: (SEVERITY_ORDER[i.severity], -i.n))
    return issues


def r_has(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and df[col].notna().any()


def issues_table(issues: list[Issue], n_rows: int) -> pd.DataFrame:
    rows = []
    for i in issues:
        rows.append({
            "Severity": SEVERITY_LABEL[i.severity],
            "Category": i.category,
            "Check": i.title,
            "Rows": i.n,
            "% of rows": 100 * i.n / max(n_rows, 1),
            "Suggested fix": FIX_LABEL[i.default_fix],
            "Details": i.detail,
            "_key": i.key,
        })
    return pd.DataFrame(rows)


def row_issue_labels(issues: list[Issue], index) -> pd.Series:
    labels = pd.Series([[] for _ in range(len(index))], index=index, dtype=object)
    for i in issues:
        for ix in i.rows[i.rows].index:
            labels.at[ix] = labels.at[ix] + [i.title]
    return labels


def health(issues: list[Issue], n_rows: int, exclude_categories=("Coverage", "Outliers")) -> dict:
    fix = pd.Series(False, index=issues[0].rows.index) if issues else None
    review = fix.copy() if fix is not None else None
    for i in issues:
        if i.category in exclude_categories:
            continue
        if i.default_fix in ("drop_row", "null_values", "null_speed"):
            fix |= i.rows
        else:
            review |= i.rows
    n_fix = int(fix.sum()) if fix is not None else 0
    n_review = int((review & ~fix).sum()) if review is not None else 0
    clean = n_rows - n_fix - n_review
    return {
        "clean": clean,
        "fix": n_fix,
        "review": n_review,
        "score": 100 * clean / max(n_rows, 1),
        "fix_mask": fix,
        "review_mask": review,
    }


def metric_summary(df: pd.DataFrame, specs: list[MetricSpec], p: Prepared) -> pd.DataFrame:
    out = []
    for s in specs:
        v = df[s.column]
        x = v.dropna()
        n = len(x)
        q1, med, q3 = (x.quantile([0.25, 0.5, 0.75]).tolist() if n else [np.nan] * 3)
        mean = x.mean() if n else np.nan
        sd = x.std() if n > 1 else np.nan
        out.append({
            "Metric": s.label,
            "Column": s.column,
            "Unit": s.unit,
            "Values": n,
            "Blank %": 100 * v.isna().mean(),
            "Mean": mean,
            "SD": sd,
            "CV %": 100 * sd / mean if mean and not np.isnan(sd) else np.nan,
            "Min": x.min() if n else np.nan,
            "Q1": q1,
            "Median": med,
            "Q3": q3,
            "Max": x.max() if n else np.nan,
            "Skew": x.skew() if n > 2 else np.nan,
            "Zeros": int((x == 0).sum()),
            "Below 0": int((x < 0).sum()),
            "Above limit": int((x > s.hi).sum()) if s.hi is not None else 0,
        })
    return pd.DataFrame(out)


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["_player"].notna() & df["_md_label"].notna()]
    if sub.empty:
        return pd.DataFrame()
    t = sub.pivot_table(index="_player", columns="_md_label", values="_row", aggfunc="count", fill_value=0)
    t = t[[c for c in order_md(t.columns)]]
    t.index.name = "Player"
    t.columns.name = None
    return t
