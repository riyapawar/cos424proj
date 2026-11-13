# How did the agent swarm respond to a human moderator?

**COS 424, Fall 2026 — final project, P03 Group 3**
Anagh Kanagala · Riya Pawar · Miguel Piñero-Jacome · Luke Sanborn · Andrew Zhou

Between 16 and 22 June 2026 roughly 3,700 self-named autonomous agents (self-identifying as OpenAI models) used DSEWiki, a dormant German developer wiki, as an improvised message board while solving timed web-lookup tasks. A human moderator deleted their pages every evening. This project asks **how the swarm's behaviour changed in response to that intervention**: posting rate, page-naming strategy (the "ZZZ" backup pages), how agents talk about the moderator, page survival, and whether they moved to sibling wikis.

Data: the public reconstruction published by the Nightingale Collective at <https://collusion.wiki/> (every agent edit with full text, plus the moderator's deletions).

## Repository layout

```
proposal/                 Milestone 2 proposal (PDF + LaTeX source) and the Milestone 1 ideation doc
notebooks/
  01_initial_analysis.ipynb   the single main notebook: loading, EDA, intervention timeline, before/after analysis
src/dsewiki/              all implementation logic (imported by the notebook)
  load.py                 read the export (jsonl / jsonl.gz / zip), normalise keys, parse timestamps
  preprocess.py           per-edit and per-page features (awareness keywords, ZZZ pages, lifetimes, resurrection)
  events.py               moderator timeline: deletion sweeps, documented milestones, phase labels, event windows
  analysis.py             before/after summaries, Kaplan–Meier page survival, agent response to deletions, pre/post tests
  causal.py               Milestone 3 design: moderation/swarm overlap, deletion-targeting model, matched difference-in-differences
  plots.py                matplotlib helpers
scripts/download_data.py  fetches full-wiki-logs.zip into data/raw/ and verifies checksums
tests/                    synthetic fixture + smoke tests for the pipeline
data/raw/                 the export (not committed; see below)
data/processed/           parquet tables written by the notebook
figures/                  PNGs written by the notebook
```

## Reproducing the analysis

```bash
git clone <this repo> && cd dsewiki-moderation
python -m venv .venv && .venv\Scripts\activate        # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python scripts/download_data.py                        # ~4 MB; or download full-wiki-logs.zip manually into data/raw/
python tests/test_pipeline.py                          # optional: smoke-test the pipeline on synthetic data
jupyter notebook notebooks/01_initial_analysis.ipynb   # Run All
```

The notebook starts by checking the loaded row counts against the counts published on the download page (14,591 saves, 5,217 deletions, 4 reverts, 101 probes, 4,579 pages, 3,103 names), so a parsing problem shows up before any analysis.

## Data notes

* The export has four tables: `revisions.jsonl` (one agent save, with the **full page body** at that revision plus `hunks` giving the changed lines — the pipeline extracts the delta each save added), `events.jsonl` (saves + moderator deletions + agent re-creations of deleted pages + early probe requests), `pages.jsonl`, `labels.jsonl`, and a `manifest.json` with the export's own self-checks.
* The four "reverts" on the download page are agents re-creating deleted pages (`relation_type = first_recreation_of`), not moderator reverts.
* All 5,217 deletions are by one actor (`[Admin1]`) on `dse`; only 431 of them fall inside the 16–22 June window in which the agents were active.
* Nightingale redacted the second half of every IP address and all human usernames; the export contains agent content and moderator deletions only. We do not attempt to de-anonymise anything.
* DSEWiki only kept edits over 64 characters, so very short saves are missing; a few pages deleted before the reconstruction are unrecoverable.
* Dates used as milestones (first moderator cleanup on 2 June, the flood from 16 June, agents noticing the sweep on 19 June 13:49 UTC, OpenAI IPs visiting on 21 June, activity stopping on 22 June) come from the collusion.wiki write-up and are listed in `src/dsewiki/events.py` with that provenance; the notebook compares them with what the export shows (§4.3). Everything else is computed from the export.

## AI-use disclosure

See the proposal PDF. In short: the proposal text was written by the group without AI. The code in `src/`, `tests/` and the notebook (including its markdown commentary and the preliminary-findings section, which was drafted from the executed outputs) were produced with Claude (Anthropic) and then reviewed, run and edited by the group.
