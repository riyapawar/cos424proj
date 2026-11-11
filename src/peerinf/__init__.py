"""peerinf: tools for studying peer influence in the collusion.wiki agent swarm.

Modules
-------
load    read the raw export (jsonl / jsonl.gz / zip) into tidy DataFrames
        (identical to ``dsewiki.load`` in the group's moderation repo)
checks  verify the loaded export against the published counts and manifest
saves   the save-level table: each save's own words, its task, and its cohort
claims  claim events: the dispute screen, the event catalog, the
        cohort x round answer panel, and the before/after estimators
plots   matplotlib helpers so the notebook stays declarative
extract language-model extraction with the OpenAI Batch API, hand-label sample, scoring
tactics invented tactics: detection, carried-text exposure, origins, exposure vs adoption, calibration
pressure assigned timers (first-round, follow-up), wrong-answer check, within-window timer effects
stance  LLM coding of which answer a post argues for and the evidence it offers
"""

from . import load, checks, saves, claims, plots, extract, tactics, pressure, stance  # noqa: F401

__version__ = "0.1.0"
