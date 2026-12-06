"""Build one working table from the raw upload and the column mapping.

Original columns are kept (metric columns converted to numbers in place). Internal working
columns start with an underscore and are dropped again on export.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .mapping import Mapping, to_date, to_number
from .schedule import derive_md, parse_md_code


@dataclass
class Prepared:
    df: pd.DataFrame
    original_columns: list[str]
    metric_cols: list[str]
    date_bad: pd.Series
    date_format: str | None
    placeholders: dict[str, pd.Series] = field(default_factory=dict)
    unparseable: dict[str, pd.Series] = field(default_factory=dict)
    raw_missing: dict[str, pd.Series] = field(default_factory=dict)
    md_file_unparsed: pd.Series | None = None
    has_file_md: bool = False
    has_schedule_md: bool = False


def _text(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    return s.mask(s == "")


def prepare(raw: pd.DataFrame, m: Mapping, header_row: int = 0) -> Prepared:
    df = raw.copy()
    original = list(raw.columns)
    n = len(df)
    idx = df.index
    df["_row"] = np.arange(n) + header_row + 2  # line in the file (header is line header_row+1)
    r = m.roles

    df["_player"] = _text(raw[r["player"]]) if r.get("player") else pd.Series(pd.NA, index=idx, dtype="string")

    date_bad = pd.Series(False, index=idx)
    date_fmt = None
    if r.get("date"):
        d, date_bad, date_fmt = to_date(raw[r["date"]])
        df["_date"] = d
    else:
        df["_date"] = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")

    placeholders, unparseable, raw_missing = {}, {}, {}
    metric_cols = [s.column for s in m.metrics]
    for col in metric_cols:
        txt = raw[col]
        raw_missing[col] = txt.isna() | (txt.astype("string").str.strip() == "").fillna(False)
        num, ph, bad = to_number(txt)
        df[col] = num
        placeholders[col] = ph
        unparseable[col] = bad

    for role, internal in [("satellites", "_sats"), ("hdop", "_hdop"), ("signal_loss", "_loss"),
                           ("valid_fix", "_fix"), ("duration", "_duration")]:
        df[internal] = to_number(raw[r[role]])[0] if r.get(role) else np.nan

    df["_session_type"] = _text(raw[r["session_type"]]) if r.get("session_type") else pd.NA
    df["_device"] = _text(raw[r["device"]]) if r.get("device") else pd.NA

    # Participation status: full / modified / rtp, from the values the user marked.
    status = pd.Series("full", index=idx, dtype="string")
    if r.get("status"):
        sv = _text(raw[r["status"]])
        status = status.mask(sv.isin(m.modified_values).fillna(False), "modified")
        status = status.mask(sv.isin(m.rtp_values).fillna(False), "rtp")
    df["_status"] = status

    df["_is_gk"] = False
    if r.get("position") and m.gk_values:
        df["_is_gk"] = _text(raw[r["position"]]).isin(m.gk_values).fillna(False).astype(bool)

    # MD codes from the file, if mapped.
    has_file_md = bool(r.get("md_code"))
    md_unparsed = None
    if has_file_md:
        parsed = raw[r["md_code"]].map(parse_md_code)
        df["_md_file"] = parsed.map(lambda t: t[0])
        df["_md_file_offset"] = parsed.map(lambda t: t[1]).astype(float)
        present = _text(raw[r["md_code"]]).notna()
        md_unparsed = present & df["_md_file"].isna()

    # MD codes from the schedule, if match dates are known.
    has_sched = bool(m.match_dates) and r.get("date") is not None
    if has_sched:
        der = derive_md(df["_date"], m.match_dates, m.post_window)
        df["_md_sched"] = der["md_label"]
        df["_md_sched_offset"] = der["md_offset"].astype(float)
        df["_days_to_next"] = der["days_to_next"].astype(float)
        df["_days_since_last"] = der["days_since_last"].astype(float)
        df["_congested"] = der["congested"].fillna(False).astype(bool)
    else:
        df["_days_to_next"] = np.nan
        df["_days_since_last"] = np.nan
        df["_congested"] = False

    use_sched = has_sched and (m.md_source == "schedule" or not has_file_md)
    if use_sched:
        df["_md_label"] = df["_md_sched"]
        df["_md_offset"] = df["_md_sched_offset"]
    elif has_file_md:
        df["_md_label"] = df["_md_file"]
        df["_md_offset"] = df["_md_file_offset"]
    else:
        df["_md_label"] = None
        df["_md_offset"] = np.nan
    df["_md_label"] = df["_md_label"].astype("object")
    df["_is_match"] = df["_md_offset"] == 0

    return Prepared(
        df=df,
        original_columns=original,
        metric_cols=metric_cols,
        date_bad=date_bad.fillna(False).astype(bool),
        date_format=date_fmt,
        placeholders=placeholders,
        unparseable=unparseable,
        raw_missing=raw_missing,
        md_file_unparsed=md_unparsed,
        has_file_md=has_file_md,
        has_schedule_md=has_sched,
    )
