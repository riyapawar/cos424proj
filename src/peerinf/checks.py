"""Checks that the export loaded correctly, before any analysis.

The same checks as the group's moderation notebook (``cos424proj``): the row
counts on the download page, and the export's own manifest self-checks.  A
mismatch here means a parsing problem, not a finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Published on https://collusion.wiki/explorer/download
PUBLISHED = {"save": 14591, "delete": 5217, "recreate": 4, "probe": 101, "pages": 4579, "names": 3103}

# Exact event types in the export -> our classes.  'revert' in the export is an
# *agent* re-creating a deleted page (relation first_recreation_of), not a
# moderator revert, so we call it 'recreate'.
EVENT_CLASS = {"save": "save", "delete": "delete", "revert": "recreate", "probe": "probe"}


def event_class(events: pd.DataFrame) -> pd.Series:
    """save / delete / recreate / probe / other for each row of events.jsonl."""
    k = events["kind"].str.lower()
    out = k.map(EVENT_CLASS)
    fb = np.select(
        [k.str.contains("del|lösch|remov"), k.str.contains("revert|restor|undo|recreat"),
         k.str.contains("probe|attempt|fail"), k.str.contains("sav|edit")],
        ["delete", "recreate", "probe", "save"], default="other")
    return out.fillna(pd.Series(fb, index=events.index))


def published_counts(ex, published: dict | None = None) -> pd.DataFrame:
    """Loaded counts next to the counts on the download page."""
    published = PUBLISHED if published is None else published
    got = event_class(ex.events).value_counts().to_dict()
    loaded = {k: got.get(k, 0) for k in ("save", "delete", "recreate", "probe")}
    loaded["pages"] = len(ex.pages)
    loaded["names"] = len(ex.labels)
    df = pd.DataFrame({"published": published, "loaded": loaded})
    df["match"] = df["published"] == df["loaded"]
    return df


def manifest_checks(ex) -> pd.Series:
    """Summary of the self-checks Nightingale ran when building the export."""
    checks = ex.manifest.get("checks", [])
    return pd.Series({
        "generated_at": ex.manifest.get("generated_at"),
        "cut": ex.manifest.get("cut"),
        "n_checks": len(checks),
        "all_passed": all(c.get("ok") for c in checks) if checks else None,
    })


def assert_ok(ex) -> None:
    """Raise if any published count does not match."""
    pc = published_counts(ex)
    bad = pc[~pc["match"]]
    if len(bad):
        raise AssertionError(f"loaded counts differ from the published ones:\n{bad}")
