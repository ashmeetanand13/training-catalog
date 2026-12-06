"""Work out which column is which, and turn messy text into numbers and dates.

Every GPS vendor, and every analyst's spreadsheet, names columns differently. Each role
below has aliases; the best-scoring column is suggested and the user can override it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NONE = "— none —"

# Context roles: who, when, what kind of session.
ROLES: dict[str, dict] = {
    "player": {"label": "Player", "aliases": ["player", "player id", "player name", "athlete", "athlete name", "name", "athlete id", "squad member"]},
    "date": {"label": "Session date", "aliases": ["date", "session date", "day", "start date", "datetime", "timestamp", "session start", "date time"]},
    "md_code": {"label": "MD code (matchday proximity)", "aliases": ["md", "md code", "matchday proximity", "md proximity", "match day code", "md day", "day code", "matchday code", "md label", "proximity"]},
    "session_type": {"label": "Session type", "aliases": ["session type", "type", "activity", "session", "activity type", "session name", "drill type", "tag"]},
    "status": {"label": "Participation / status", "aliases": ["status", "participation", "session status", "modified", "rtp", "availability", "training status", "involvement"]},
    "position": {"label": "Position", "aliases": ["position", "pos", "role", "positional group", "position group"]},
    "duration": {"label": "Duration (min)", "aliases": ["duration", "duration min", "duration mins", "minutes", "total duration", "session duration", "mins", "time"]},
    "device": {"label": "Device / unit", "aliases": ["device", "device id", "unit", "unit id", "vest", "pod", "serial", "tracker"]},
    "session_id": {"label": "Session / record ID", "aliases": ["record id", "session id", "id", "activity id", "row id"]},
}

# Signal-quality roles, used for the GPS reliability checks.
SIGNAL_ROLES: dict[str, dict] = {
    "satellites": {"label": "Satellite count", "aliases": ["satellites", "satellite count", "sats", "no of satellites", "num sats", "sat count"]},
    "hdop": {"label": "HDOP", "aliases": ["hdop", "dop", "horizontal dilution", "mean hdop", "avg hdop"]},
    "signal_loss": {"label": "Signal loss %", "aliases": ["signal loss", "signal loss pct", "gps signal loss pct", "dropout", "lost signal", "signal dropout"]},
    "valid_fix": {"label": "Valid fix %", "aliases": ["valid fix", "valid fix pct", "fix quality", "gps quality", "fix pct"]},
}

# Load metrics. lo/hi are plausibility limits for ONE session, illustrative and editable.
# Specific kinds come first so "HSR distance" is not read as total distance.
METRIC_KINDS: dict[str, dict] = {
    "hsr": {"label": "HSR distance", "unit": "m", "lo": 0, "hi": 3500, "speed_based": True,
            "aliases": ["hsr", "high speed running", "high speed distance", "hsd", "high speed", "zone 5", "z5", "hi speed", "hsr distance"]},
    "sprint": {"label": "Sprint distance", "unit": "m", "lo": 0, "hi": 1500, "speed_based": True,
               "aliases": ["sprint", "sprint distance", "zone 6", "z6", "vhsr", "very high speed", "sprinting"]},
    "meterage": {"label": "Distance per minute", "unit": "m/min", "lo": 0, "hi": 250, "speed_based": False,
                 "aliases": ["m min", "meterage", "distance per min", "per min", "metres per minute", "meters per minute"]},
    "acc_dec": {"label": "Accels + decels", "unit": "count", "lo": 0, "hi": 900, "speed_based": False,
                "aliases": ["acc dec", "accel decel", "accels decels", "acc decel", "accel dec", "acc and dec"]},
    "accel": {"label": "Accelerations", "unit": "count", "lo": 0, "hi": 500, "speed_based": False,
              "aliases": ["acc", "accel", "accels", "accelerations", "acceleration", "accelerations count", "acceleration count", "acc count"]},
    "decel": {"label": "Decelerations", "unit": "count", "lo": 0, "hi": 500, "speed_based": False,
              "aliases": ["dec", "decel", "decels", "decelerations", "deceleration", "decelerations count", "deceleration count", "dec count"]},
    "max_speed": {"label": "Max speed", "unit": "km/h", "lo": 0, "hi": 40, "speed_based": True,
                  "aliases": ["max speed", "max velocity", "top speed", "vmax", "peak speed", "maximum speed", "max vel", "max speed kmh", "peak velocity"]},
    "player_load": {"label": "Player load", "unit": "AU", "lo": 0, "hi": 2500, "speed_based": False,
                    "aliases": ["player load", "playerload", "pl", "load", "body load", "dynamic stress load"]},
    "total_distance": {"label": "Total distance", "unit": "m", "lo": 0, "hi": 18000, "speed_based": False,
                       "aliases": ["total distance", "distance", "td", "total dist", "distance m", "odometer", "total distance m"]},
    "other": {"label": "Other metric", "unit": "", "lo": None, "hi": None, "speed_based": False, "aliases": []},
}

PLACEHOLDERS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "—", "?", "#n/a", "#value!", "#div/0!", "missing", "nil", "x", ".", "dnp", "n.a."}

MATCH_WORDS = ("match", "game", "fixture", "competitive", "league", "cup")


def norm(name: str) -> str:
    s = str(name).lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)  # drop units in brackets
    s = s.replace("%", " pct ").replace("/", " ").replace("+", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _alias_score(name: str, aliases: list[str]) -> int:
    n = norm(name)
    words = set(n.split())
    best = 0
    for a in aliases:
        if n == a:
            best = max(best, 4)
        elif re.search(rf"(^| ){re.escape(a)}( |$)", n):
            best = max(best, 3 if len(a.split()) > 1 else 2)
        elif len(a) > 3 and a in n:
            best = max(best, 1)
        elif a in words:
            best = max(best, 2)
    return best


def classify_metric(name: str) -> str:
    for kind, spec in METRIC_KINDS.items():
        if kind == "other":
            continue
        if _alias_score(name, spec["aliases"]) >= 2:
            return kind
    return "other"


# ---------------------------------------------------------------------------- conversion

def to_number(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (numbers, placeholder_mask, unparseable_mask).

    Placeholders such as "N/A" or "-" become missing. Thousands separators, unit suffixes
    and decimal commas are handled. Anything else that is not a number is unparseable.
    """
    if pd.api.types.is_bool_dtype(series):
        series = series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce").astype(float)
        none = pd.Series(False, index=series.index)
        return num, none, none
    s = series.astype("string").str.strip()
    missing = s.isna()
    lower = s.str.lower()
    placeholder = lower.isin(PLACEHOLDERS) & ~missing
    cleaned = s.where(~placeholder)
    cleaned = cleaned.str.replace(r"(?i)\s*(km/h|kmh|m/s|mins?|au|m|%|s)$", "", regex=True)
    cleaned = cleaned.str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
    sample = cleaned.dropna()
    thousands = sample.str.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?").mean() if len(sample) else 0
    decimal_comma = sample.str.fullmatch(r"-?\d+,\d+").mean() if len(sample) else 0
    has_dot = sample.str.contains(".", regex=False).mean() if len(sample) else 0
    if thousands and thousands >= decimal_comma:
        cleaned = cleaned.str.replace(",", "", regex=False)
    elif decimal_comma > 0 and has_dot == 0:
        cleaned = cleaned.str.replace(",", ".", regex=False)
    num = pd.to_numeric(cleaned, errors="coerce").astype(float)
    unparseable = num.isna() & cleaned.notna()
    return num, placeholder.fillna(False).astype(bool), unparseable.fillna(False).astype(bool)


DATE_FORMATS = [
    "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%d/%m/%y",
    "%m/%d/%y", "%d %b %Y", "%d-%b-%Y", "%d %B %Y", "%b %d %Y", "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
    "%Y-%m-%d %H:%M",
]


def to_date(series: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    """Return (normalised dates, unparseable_mask, description of the format used).

    Ambiguous day/month strings are read day-first (UK convention) unless the data only
    fits month-first.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        d = pd.to_datetime(series, errors="coerce")
        try:
            d = d.dt.tz_localize(None)
        except (TypeError, AttributeError):
            pass
        return d.dt.normalize(), d.isna() & series.notna(), "already dates"
    present = series.notna() & (series.astype("string").str.strip() != "")
    if pd.api.types.is_numeric_dtype(series) or pd.to_numeric(series, errors="coerce").between(20000, 80000).mean() > 0.8:
        nums = pd.to_numeric(series, errors="coerce")
        if nums.between(20000, 80000).mean() > 0.8:
            d = pd.to_datetime(nums, unit="D", origin="1899-12-30", errors="coerce")
            return d.dt.normalize(), d.isna() & present, "Excel serial numbers"
    s = series.astype("string").str.strip()
    tried = []
    for fmt in DATE_FORMATS:
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        tried.append((int(d.notna().sum()), fmt, d))
    tried.sort(key=lambda t: -t[0])  # stable: day-first formats win ties
    best_ok, best_fmt, best = tried[0]
    used = [best_fmt] if best_ok else []
    for ok, fmt, d in tried[1:]:  # fill rows written in a second format
        if ok == 0 or not best.isna().any():
            continue
        fill = best.isna() & d.notna()
        if fill.any():
            best = best.where(~fill, d)
            used.append(fmt)
    best_ok = int(best.notna().sum())
    best_fmt = " + ".join(used[:3]) if used else None
    if best_ok < 0.5 * int(present.sum()):
        d1 = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
        if d1.notna().sum() > best_ok:
            best, best_fmt = d1, "mixed formats (day first)"
    d = best
    try:
        d = d.dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    return d.dt.normalize(), d.isna() & present, best_fmt or "unknown"


# ---------------------------------------------------------------------------- guessing

def _content_bonus(role: str, col: pd.Series) -> float:
    vals = col.dropna()
    if vals.empty:
        return -5
    sample = vals.head(400)
    if role == "date":
        _, bad, _ = to_date(sample)
        rate = 1 - bad.mean()
        return 3 * rate - 1.5
    if role == "md_code":
        from .schedule import parse_md_code
        rate = sample.map(lambda v: parse_md_code(v)[0] is not None).mean()
        return 4 * rate - 2
    if role == "player":
        nums, _, bad = to_number(sample)
        if nums.notna().mean() > 0.9 and ((nums.dropna() % 1 != 0).mean() > 0.2 or nums.nunique() > 60):
            return -3  # decimals or hundreds of distinct numbers: a metric, not a player
        uniq = sample.nunique()
        return 1 if 2 <= uniq <= max(80, 0.5 * len(sample)) else -1
    if role in ("satellites", "hdop", "signal_loss", "valid_fix", "duration"):
        nums, _, _ = to_number(sample)
        return 0.5 if nums.notna().mean() > 0.8 else -3
    return 0


def guess_roles(df: pd.DataFrame) -> dict[str, str | None]:
    """Best column for each context and signal role (each column used once)."""
    all_roles = {**ROLES, **SIGNAL_ROLES}
    candidates = []
    for role, spec in all_roles.items():
        for col in df.columns:
            s = _alias_score(col, spec["aliases"])
            if s == 0:
                continue
            candidates.append((s + _content_bonus(role, df[col]), role, col))
    candidates.sort(key=lambda t: -t[0])
    chosen: dict[str, str | None] = {r: None for r in all_roles}
    used: set[str] = set()
    for score, role, col in candidates:
        if score < 1.5 or chosen[role] is not None or col in used:
            continue
        chosen[role] = col
        used.add(col)
    return chosen


def numeric_share(col: pd.Series) -> float:
    vals = col.dropna()
    if vals.empty:
        return 0.0
    nums, placeholder, _ = to_number(vals.head(500))
    denom = max(1, len(nums) - int(placeholder.sum()))
    return float(nums.notna().sum()) / denom


def guess_metrics(df: pd.DataFrame, roles: dict[str, str | None]) -> list[str]:
    used = {c for c in roles.values() if c}
    out = []
    for col in df.columns:
        if col in used:
            continue
        n = norm(col)
        if re.search(r"\b(id|cycle|week|year|month|hz|sampling|number|no|jersey|shirt|age|height|weight)\b", n):
            continue
        if numeric_share(df[col]) < 0.7:
            continue
        kind = classify_metric(col)
        if kind != "other":
            out.append(col)
    if not out:  # fall back to any numeric columns
        out = [c for c in df.columns if c not in used and numeric_share(df[c]) >= 0.9][:8]
    return out


@dataclass
class MetricSpec:
    column: str
    kind: str
    label: str
    unit: str
    lo: float | None
    hi: float | None
    speed_based: bool
    note: str = ""


def metric_specs(df: pd.DataFrame, metrics: list[str]) -> list[MetricSpec]:
    specs = []
    for col in metrics:
        kind = classify_metric(col)
        base = METRIC_KINDS[kind]
        unit, lo, hi, note = base["unit"], base["lo"], base["hi"], ""
        nums, _, _ = to_number(df[col])
        med = nums.median()
        if kind == "max_speed" and pd.notna(med) and med < 12:
            unit, hi, note = "m/s", 11.5, "Looks like m/s, so limits use m/s."
        if kind == "total_distance" and pd.notna(med) and med < 30:
            unit, hi, note = "km", 18, "Looks like km, so limits use km."
        label = col if kind == "other" else base["label"]
        if kind != "other" and sum(1 for c in metrics if classify_metric(c) == kind) > 1:
            label = col  # two columns of the same kind: keep the real names
        specs.append(MetricSpec(col, kind, label, unit, lo, hi, base["speed_based"], note))
    return specs


# ---------------------------------------------------------------------------- status

MODIFIED_WORDS = ("modif", "partial", "adapted", "reduced", "individual", "indiv", "left early", "limited", "part")
RTP_WORDS = ("rtp", "return", "rehab", "reintegration", "build up", "build-up", "comeback")


def guess_status_values(values: list[str]) -> tuple[list[str], list[str]]:
    mod, rtp = [], []
    for v in values:
        low = str(v).lower()
        if any(w in low for w in RTP_WORDS):
            rtp.append(v)
        elif any(w in low for w in MODIFIED_WORDS):
            mod.append(v)
    return mod, rtp


def guess_match_values(values: list[str]) -> list[str]:
    return [v for v in values if any(w in str(v).lower() for w in MATCH_WORDS) or str(v).strip().upper() == "MD"]


def guess_gk_values(values: list[str]) -> list[str]:
    return [v for v in values if re.search(r"\b(gk|goalkeeper|keeper|goalie)\b", str(v).lower())]


@dataclass
class Mapping:
    roles: dict[str, str | None]
    metrics: list[MetricSpec]
    md_source: str = "column"  # "column" or "schedule"
    match_dates: list = field(default_factory=list)
    post_window: int = 2
    modified_values: list[str] = field(default_factory=list)
    rtp_values: list[str] = field(default_factory=list)
    gk_values: list[str] = field(default_factory=list)
    match_type_values: list[str] = field(default_factory=list)


def as_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: to_number(df[c])[0] for c in cols}, index=df.index)


def safe_unique(series: pd.Series, limit: int = 200) -> list[str]:
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    return sorted(vals.unique().tolist())[:limit]


def coerce_all(df: pd.DataFrame, cols: list[str]) -> dict[str, dict]:
    """Conversion report per column: placeholder and unparseable counts."""
    report = {}
    for c in cols:
        _, ph, bad = to_number(df[c])
        report[c] = {"placeholders": int(ph.sum()), "unparseable": int(bad.sum())}
    return report


def np_float(x):
    return float(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else None
