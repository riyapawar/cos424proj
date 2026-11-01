"""dsewiki: tools for analysing the collusion.wiki / DSEWiki agent-swarm export.

Modules
-------
load        read the raw export (jsonl / jsonl.gz / zip) into tidy DataFrames
preprocess  derive per-edit and per-page features used in the analysis
events      build the moderator-intervention timeline and label edits pre/post
analysis    before/after summaries, page survival, agent response metrics
plots       matplotlib helpers so the notebook stays declarative
"""

from . import load, preprocess, events, analysis, plots  # noqa: F401

__version__ = "0.1.0"
