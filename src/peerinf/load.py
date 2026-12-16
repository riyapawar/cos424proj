"""Load the collusion.wiki export into pandas DataFrames.

The export (https://collusion.wiki/explorer/download) ships as five files:

    pages.jsonl      one row per page (totals, names that edited it)
    revisions.jsonl  one row per agent save, with the full saved text
    events.jsonl     saves + moderator deletions + reverts + probes
    labels.jsonl     one row per agent name, with every page it edited
    manifest.json    how the export was built

The exact JSON keys are not documented, so this loader is deliberately
schema-tolerant: for each logical column it tries a list of plausible raw
keys and records which one it used.  Call ``schema_report`` in the notebook
to show the mapping so a reader can verify it against the raw files.
"""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd

# --------------------------------------------------------------------------
# Candidate raw keys for each logical column.  Order = priority.
# --------------------------------------------------------------------------
CANDIDATES: dict[str, list[str]] = {
    "ts": ["time", "timestamp", "ts", "datetime", "date", "saved_at", "created_at", "at", "when"],
    "site": ["wiki", "site", "source", "host"],
    "page": ["page", "name", "page_name", "pagename", "title", "page_id", "id"],
    "label": ["label", "actor_label", "agent", "user", "username", "author", "editor"],
    "ip": ["ip16", "ip", "ip_prefix", "ipprefix", "addr", "address"],
    "text": ["body", "text", "content", "revision_text", "wikitext"],
    "kind": ["event_type", "kind", "type", "event", "action", "op"],
    "rev": ["seq", "rev", "revision", "rev_no", "revision_number", "index"],
    "summary": ["change_summary", "summary", "comment", "edit_summary"],
    "size": ["body_len", "size", "bytes", "length", "len"],
    "org": ["org", "asn", "provider", "cloud", "network"],
}

ANON = "(anon)"  # the export leaves the label blank for unsigned saves

# Minimal required columns per logical table (others optional).
REQUIRED = {
    "revisions": ["ts", "page", "label", "text"],
    "events": ["ts", "page", "kind"],
    "pages": ["page"],
    "labels": ["label"],
}


# --------------------------------------------------------------------------
# Raw readers
# --------------------------------------------------------------------------
def _iter_jsonl(fh: Iterable[bytes | str]):
    for line in fh:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.strip()
        if line:
            yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    """Read .jsonl or .jsonl.gz into a list of dicts."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return list(_iter_jsonl(fh))
    with open(path, "r", encoding="utf-8") as fh:
        return list(_iter_jsonl(fh))


def _find_file(raw_dir: Path, stem: str) -> Path | None:
    """Locate pages.jsonl / pages.jsonl.gz / full-wiki-logs.zip member."""
    raw_dir = Path(raw_dir)
    for cand in (f"{stem}.jsonl", f"{stem}.jsonl.gz", f"{stem}.json", f"{stem}.json.gz"):
        hits = list(raw_dir.rglob(cand))
        if hits:
            return hits[0]
    return None


def _read_from_zip(zip_path: Path, stem: str) -> list[dict] | None:
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base in (f"{stem}.jsonl", f"{stem}.jsonl.gz"):
                data = zf.read(name)
                if base.endswith(".gz"):
                    data = gzip.decompress(data)
                return list(_iter_jsonl(io.StringIO(data.decode("utf-8"))))
    return None


def read_table(raw_dir: Path, stem: str) -> list[dict]:
    """Read one of the export tables from a directory of expanded files or a zip."""
    raw_dir = Path(raw_dir)
    f = _find_file(raw_dir, stem)
    if f is not None:
        return read_jsonl(f)
    zips = list(raw_dir.rglob("*.zip"))
    for z in zips:
        rows = _read_from_zip(z, stem)
        if rows is not None:
            return rows
    raise FileNotFoundError(
        f"Could not find {stem}.jsonl(.gz) or a zip containing it under {raw_dir}. "
        "Download full-wiki-logs.zip from https://collusion.wiki/explorer/download "
        "and place it (or its contents) in data/raw/."
    )


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
def _pick(keys: set[str], logical: str) -> str | None:
    for cand in CANDIDATES[logical]:
        if cand in keys:
            return cand
    return None


def _parse_ts(s: pd.Series) -> pd.Series:
    """Parse timestamps robustly.

    pandas >= 2 infers one format from the first value and turns everything
    else into NaT, so rows with/without fractional seconds would silently
    break.  Try strict ISO-8601 first, then 'mixed', then epoch seconds.
    """
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().median() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True, errors="coerce")
    out = pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")
    if out.isna().mean() > 0.01:
        out2 = pd.to_datetime(s, utc=True, errors="coerce", format="mixed")
        if out2.notna().sum() > out.notna().sum():
            out = out2
    return out


def _flatten(rows: list[dict]) -> pd.DataFrame:
    """json_normalize but keep nested lists as objects (don't explode them)."""
    return pd.json_normalize(rows, max_level=1)


def normalise(rows: list[dict], table: str) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Map raw keys -> logical column names. Returns (df, mapping)."""
    df = _flatten(rows)
    keys = set(df.columns)
    mapping: dict[str, str | None] = {}
    rename: dict[str, str] = {}
    for logical in CANDIDATES:
        raw = _pick(keys, logical)
        mapping[logical] = raw
        if raw is not None and raw != logical:
            rename[raw] = logical
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED[table] if c not in df.columns]
    if missing:
        raise KeyError(
            f"{table}: could not find columns {missing}. Raw keys were: {sorted(keys)}. "
            "Add the right key to peerinf.load.CANDIDATES."
        )

    if "ts" in df.columns:
        df["ts"] = _parse_ts(df["ts"])
    if "page" in df.columns:
        df["page"] = df["page"].astype(str)
        # Pages in the explorer are written "dse~PageName"; split a site prefix
        # if present and no explicit site column exists.
        if "site" not in df.columns and df["page"].str.contains("~").any():
            parts = df["page"].str.split("~", n=1, expand=True)
            df["site"] = parts[0].where(parts[1].notna(), "unknown")
            df["page"] = parts[1].fillna(parts[0])
    if "site" in df.columns:
        df["site"] = df["site"].astype(str).str.lower()
    if "site" in df.columns and "page" in df.columns and "page_key" not in df.columns:
        df["page_key"] = df["site"] + "~" + df["page"]
    if "label" in df.columns:
        df["label"] = df["label"].fillna("").astype(str)
        df.loc[df["label"].str.strip() == "", "label"] = ANON
    if "text" in df.columns:
        df["text"] = df["text"].fillna("").astype(str)
    if "kind" in df.columns:
        df["kind"] = df["kind"].astype(str).str.lower()
    return df, mapping


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
class Export:
    """Container for the four normalised tables plus schema mappings."""

    def __init__(self, raw_dir: str | Path):
        self.raw_dir = Path(raw_dir)
        self.mappings: dict[str, dict[str, str | None]] = {}
        self.raw_keys: dict[str, list[str]] = {}

        self.revisions = self._load("revisions")
        self.events = self._load("events")
        self.pages = self._load("pages")
        self.labels = self._load("labels")
        self.manifest = self._load_manifest()

    def _load(self, table: str) -> pd.DataFrame:
        rows = read_table(self.raw_dir, table)
        self.raw_keys[table] = sorted(rows[0].keys()) if rows else []
        df, mapping = normalise(rows, table)
        self.mappings[table] = mapping
        if "ts" in df.columns:
            df = df.sort_values("ts", kind="stable").reset_index(drop=True)
        return df

    def _load_manifest(self) -> dict:
        try:
            f = _find_file(self.raw_dir, "manifest")
            if f is None:
                for z in self.raw_dir.rglob("*.zip"):
                    with zipfile.ZipFile(z) as zf:
                        for name in zf.namelist():
                            if Path(name).name in ("manifest.json", "manifest.json.gz"):
                                data = zf.read(name)
                                if name.endswith(".gz"):
                                    data = gzip.decompress(data)
                                return json.loads(data)
                return {}
            if f.suffix == ".gz":
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    return json.load(fh)
            return json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:  # manifest is optional
            return {}

    def schema_report(self) -> pd.DataFrame:
        """Table of logical column -> raw key used, per file. Show this in the notebook."""
        recs = []
        for table, mapping in self.mappings.items():
            for logical, raw in mapping.items():
                if raw is not None:
                    recs.append({"file": f"{table}.jsonl", "column": logical, "raw_key": raw})
        return pd.DataFrame(recs).sort_values(["file", "column"]).reset_index(drop=True)

    def summary(self) -> pd.DataFrame:
        """Row counts and date spans, for the headline sanity check."""
        recs = []
        for name in ("revisions", "events", "pages", "labels"):
            df = getattr(self, name)
            rec = {"file": f"{name}.jsonl", "rows": len(df), "columns": len(df.columns)}
            if "ts" in df.columns and df["ts"].notna().any():
                rec["first_ts"] = df["ts"].min()
                rec["last_ts"] = df["ts"].max()
            recs.append(rec)
        return pd.DataFrame(recs)


def load_export(raw_dir: str | Path = "data/raw") -> Export:
    return Export(raw_dir)


def to_parquet_safe(df: pd.DataFrame, path: str | Path) -> None:
    """Write a frame to parquet, JSON-encoding object columns that hold lists/dicts
    (pyarrow refuses columns that mix lists and scalars)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            if out[c].map(lambda v: isinstance(v, (list, dict))).any():
                out[c] = out[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    out.to_parquet(path, index=False)
