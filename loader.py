"""Read almost any tabular file a GPS system or a staff member exports.

Handles CSV/TSV/TXT with unknown delimiters and encodings, Excel workbooks (any sheet),
JSON and Parquet. Vendor exports often carry a few metadata lines above the real header,
so the header row is detected rather than assumed.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

import pandas as pd

TEXT_TYPES = {"csv", "tsv", "txt"}
EXCEL_TYPES = {"xlsx", "xlsm", "xls"}
SUPPORTED_TYPES = sorted(TEXT_TYPES | EXCEL_TYPES | {"json", "parquet"})


@dataclass
class LoadResult:
    data: pd.DataFrame
    kind: str
    header_row: int = 0
    sheets: list[str] = field(default_factory=list)
    sheet: str | None = None
    encoding: str | None = None
    delimiter: str | None = None
    notes: list[str] = field(default_factory=list)


def _extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else "csv"


def _decode(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _sniff_delimiter(text: str) -> str:
    sample = [ln for ln in text.splitlines()[:60] if ln.strip()]
    best, best_score = ",", -1.0
    for d in [",", ";", "\t", "|"]:
        counts = [ln.count(d) for ln in sample]
        if not counts or max(counts) == 0:
            continue
        top = max(counts)
        # Reward delimiters that give a consistent, wide table.
        consistent = sum(1 for c in counts if c == top) / len(counts)
        score = top * consistent
        if score > best_score:
            best, best_score = d, score
    return best


def detect_header_row(raw: pd.DataFrame, max_scan: int = 30) -> int:
    """Index of the first row that looks like a header: wide, mostly text, followed by data."""
    if raw.empty:
        return 0
    widths = raw.notna().sum(axis=1)
    full = widths.max()
    for i in range(min(max_scan, len(raw))):
        row = raw.iloc[i]
        filled = row.notna().sum()
        if filled < max(2, 0.6 * full):
            continue
        values = [str(v).strip() for v in row.dropna()]
        texty = sum(1 for v in values if not _looks_numeric(v))
        if texty >= 0.6 * len(values):
            return i
    return 0


def _looks_numeric(value: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[\d.,]+(e[-+]?\d+)?", value.replace(" ", ""), flags=re.I))


def _promote_header(raw: pd.DataFrame, header_row: int) -> pd.DataFrame:
    header = raw.iloc[header_row].tolist()
    body = raw.iloc[header_row + 1 :].reset_index(drop=True)
    body.columns = clean_column_names(header)
    body = body.dropna(axis=1, how="all")
    return body


def clean_column_names(names) -> list[str]:
    out, seen = [], {}
    for i, n in enumerate(names):
        name = "" if n is None or (isinstance(n, float) and pd.isna(n)) else str(n)
        name = re.sub(r"\s+", " ", name).strip() or f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 0
        out.append(name)
    return out


def list_sheets(raw: bytes, name: str) -> list[str]:
    if _extension(name) not in EXCEL_TYPES:
        return []
    with pd.ExcelFile(io.BytesIO(raw)) as xl:
        return [str(s) for s in xl.sheet_names]


def read_any(raw: bytes, name: str, sheet: str | None = None, header_row: int | None = None) -> LoadResult:
    """Read bytes of an uploaded file into a DataFrame of strings/numbers, header detected."""
    ext = _extension(name)
    notes: list[str] = []

    if ext in EXCEL_TYPES:
        sheets = list_sheets(raw, name)
        chosen = sheet if sheet in sheets else (sheets[0] if sheets else 0)
        grid = pd.read_excel(io.BytesIO(raw), sheet_name=chosen, header=None)
        grid = grid.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        hr = detect_header_row(grid) if header_row is None else header_row
        data = _promote_header(grid, hr)
        if hr:
            notes.append(f"Skipped {hr} line(s) above the header.")
        return LoadResult(data, "excel", hr, sheets, str(chosen), notes=notes)

    if ext == "json":
        data = pd.read_json(io.BytesIO(raw))
        data.columns = clean_column_names(data.columns)
        return LoadResult(data, "json")

    if ext == "parquet":
        data = pd.read_parquet(io.BytesIO(raw))
        data.columns = clean_column_names(data.columns)
        return LoadResult(data, "parquet")

    text, encoding = _decode(raw)
    delimiter = "\t" if ext == "tsv" else _sniff_delimiter(text)
    # csv.reader copes with ragged rows (metadata lines above the header are often narrower).
    records = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if any(c.strip() for c in r)]
    width = max((len(r) for r in records), default=0)
    grid = pd.DataFrame([r + [""] * (width - len(r)) for r in records], dtype=object)
    grid = grid.apply(lambda c: c.str.strip()).replace("", None)
    grid = grid.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    hr = detect_header_row(grid) if header_row is None else header_row
    data = _promote_header(grid, hr)
    if hr:
        notes.append(f"Skipped {hr} line(s) above the header.")
    if encoding not in ("utf-8", "utf-8-sig"):
        notes.append(f"Read with {encoding} encoding.")
    return LoadResult(data, "text", hr, encoding=encoding, delimiter=delimiter, notes=notes)
