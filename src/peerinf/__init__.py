"""peerinf: how answers spread through the collusion.wiki agent swarm.

Modules
-------
load        read the raw export (jsonl / jsonl.gz / zip) into tidy DataFrames
            (identical to ``dsewiki.load`` in the group's moderation repo)
checks      verify the loaded export against the published counts and manifest
saves       the save-level table: each save's own words, its task, and its cohort
answers     cached saves table, value parsing, and the cleaned answer tables
extract     LLM pass 1: every answer in a post (OpenAI Batch API plumbing shared by all passes)
stance      LLM pass 2: which answer a post argues for and the evidence it offers
basis       LLM pass 3: how an agent got its answer (own check, peer, wiki record, ...)
conformity  majority-vs-minority examples and the wiki-state features
glauber     the pick as a coupling (Glauber / Ising) model, after El et al. 2026

Modules are imported on use (``from peerinf import answers``), not here, so that
loading one does not pull in the others.
"""

__version__ = "0.2.0"
