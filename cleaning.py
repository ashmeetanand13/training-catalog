"""Apply a cleaning plan and build the exports: cleaned data, full audit trail, log."""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .mapping import MetricSpec
from .outliers import Result
from .quality import FIX_LABEL, Issue

OUTLIER_KEY = "outliers"


@dataclass
class CleanOutput:
    cleaned: pd.DataFrame
    audit: pd.DataFrame
    log: pd.DataFrame
    dropped: pd.Series
    blanked: pd.DataFrame


def outlier_issue(res: Result, label: str) -> Issue:
    rows = res.any_out
    cells = {c: res.flags[c] for c in res.metrics if res.flags[c].any()}
    return Issue(
        key=OUTLIER_KEY, category="Outliers", title=f"Statistical outlier ({label})", severity="medium",
        rows=rows, columns=list(cells), cells=cells,
        why="Outside the cut-off for its comparison group in the Outlier lab. Statistically unusual is not the same "
            "as wrong: a genuine big session can be an outlier.",
        action="Keep and flag. Give each a reason (error or real) before it leaves the band.",
        fixes=["flag", "null_values", "drop_row"], default_fix="flag",
    )


def apply_plan(df: pd.DataFrame, original_cols: list[str], specs: list[MetricSpec], issues: list[Issue],
               plan: dict[str, str]) -> CleanOutput:
    """plan maps issue key -> fix ('drop_row' | 'null_values' | 'null_speed' | 'flag')."""
    idx = df.index
    metric_cols = [s.column for s in specs]
    speed_cols = [s.column for s in specs if s.speed_based]
    dropped = pd.Series(False, index=idx)
    drop_reason = pd.Series("", index=idx, dtype=object)
    blanked = pd.DataFrame(False, index=idx, columns=metric_cols)
    flags = pd.Series([[] for _ in range(len(idx))], index=idx, dtype=object)
    log = []

    for issue in issues:
        if issue.category == "Coverage":  # informational, nothing to clean
            continue
        fix = plan.get(issue.key, issue.default_fix)
        for ix in issue.rows[issue.rows].index:
            flags.at[ix] = flags.at[ix] + [issue.title]
        if fix == "drop_row":
            new = issue.rows & ~dropped
            drop_reason[new] = issue.title
            dropped |= issue.rows
            log.append({"Check": issue.title, "Action": FIX_LABEL[fix], "Rows": int(new.sum()), "Values blanked": 0})
        elif fix in ("null_values", "null_speed"):
            n_vals = 0
            targets = issue.cells.items() if fix == "null_values" else [(c, issue.rows) for c in speed_cols]
            for col, mask in targets:
                if col not in blanked.columns:
                    continue
                newly = mask & df[col].notna() & ~blanked[col]
                n_vals += int(newly.sum())
                blanked[col] |= mask.reindex(idx, fill_value=False)
            log.append({"Check": issue.title, "Action": FIX_LABEL[fix], "Rows": issue.n, "Values blanked": n_vals})
        else:
            log.append({"Check": issue.title, "Action": FIX_LABEL["flag"], "Rows": issue.n, "Values blanked": 0})

    work = df.copy()
    for col in metric_cols:
        work.loc[blanked[col], col] = np.nan

    export = _export_frame(work, original_cols)
    export["dq_issues"] = flags.map(lambda x: "; ".join(dict.fromkeys(x)))
    blank_text = blanked.apply(lambda r: ", ".join(c for c in metric_cols if r[c]), axis=1) if metric_cols else ""
    export["dq_values_blanked"] = blank_text
    export["dq_action"] = np.where(dropped, "dropped: " + drop_reason.astype(str),
                                   np.where(export["dq_values_blanked"] != "", "kept, values blanked",
                                            np.where(export["dq_issues"] != "", "kept, flagged", "kept")))
    audit = export.copy()
    cleaned = export[~dropped].drop(columns=["dq_action"])
    return CleanOutput(cleaned=cleaned, audit=audit, log=pd.DataFrame(log), dropped=dropped, blanked=blanked)


def _export_frame(work: pd.DataFrame, original_cols: list[str]) -> pd.DataFrame:
    out = work[original_cols].copy()
    out.insert(0, "source_line", work["_row"])
    if work["_md_label"].notna().any():
        out["md_code"] = work["_md_label"]
    if work["_days_to_next"].notna().any():
        out["days_to_next_match"] = work["_days_to_next"]
        out["days_since_last_match"] = work["_days_since_last"]
        out["congested_week"] = work["_congested"]
    if "_status" in work and (work["_status"] != "full").any():
        out["participation_flag"] = work["_status"]
    return out


def before_after(df: pd.DataFrame, out: CleanOutput, specs: list[MetricSpec]) -> pd.DataFrame:
    rows = []
    kept = ~out.dropped
    for s in specs:
        before = df[s.column].dropna()
        after = df.loc[kept & ~out.blanked[s.column], s.column].dropna()
        rows.append({
            "Metric": s.label,
            "Values before": len(before),
            "Values after": len(after),
            "Mean before": before.mean(),
            "Mean after": after.mean(),
            "SD before": before.std(),
            "SD after": after.std(),
            "Max before": before.max(),
            "Max after": after.max(),
        })
    return pd.DataFrame(rows)


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in sheets.items():
            frame.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for i, col in enumerate(frame.columns, start=1):
                width = min(48, max(10, len(str(col)) + 2, *(len(str(v)) + 2 for v in frame[col].head(200))))
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
            ws.freeze_panes = "A2"
    return buf.getvalue()
