# How did the agent swarm respond to a human moderator?

**COS 424, Fall 2026 — final project, P03 Group 3**
Anagh Kanagala · Riya Pawar · Miguel Piñero-Jacome · Luke Sanborn · Andrew Zhou

Between 16 and 22 June 2026 roughly 3,700 self-named autonomous agents (self-identifying as OpenAI models) used DSEWiki, a dormant German developer wiki, as an improvised message board while solving timed web-lookup tasks. A human moderator deleted their pages every evening. This project asks **how the swarm's behaviour changed in response to that intervention**: posting rate, page-naming strategy (the "ZZZ" backup pages), how agents talk about the moderator, page survival, and whether they moved to sibling wikis.

Data: the public reconstruction published by the Nightingale Collective at <https://collusion.wiki/> (every agent edit with full text, plus the moderator's deletions).

## Repository layout

```
notebooks/
  final_analysis.ipynb        the single main notebook for the final report (Milestone 3)
  01_initial_analysis.ipynb   the Milestone 2 notebook
src/dsewiki/              moderation, descriptive and network logic
  load.py, preprocess.py  read the export; per-save and per-page features
  events.py, analysis.py  moderator timeline, deletion sweeps, before/after summaries
  causal.py               matched difference-in-differences around each sweep
  write_network.py        handle-page network of every signed save, with a chance baseline
  editing_network.py      hubs, joins and returns within lookup tasks
  report_figs.py          figures drawn from research/outputs
  plots.py                matplotlib helpers
src/peerinf/              answers, disputes and the pick models
  saves.py, answers.py    the saves table; own answers per question
  extract.py, stance.py, basis.py   the three language-model passes
  conformity.py           disputed answers, the label, the 17 features
  glauber.py              the pull model
  evaluate.py             held-out scoring, shuffle test, weights, pull tables, hand-label scoring
research/scripts/         page_choice, participation_network, answer_agreement, advance_knowledge (and earlier screens)
research/outputs/         tables those scripts write; final_numbers.csv holds every number the report quotes
scripts/
  download_data.py        fetches the public export into data/raw and verifies checksums
  build_final_notebook.py writes notebooks/final_analysis.ipynb from a cell list
  llm_*.py, fit_glauber.py  the language-model passes (paid API) and the pull-model fit
data/raw/                 the export (not committed)
data/processed/           llm_*.parquet are committed; the other tables are rebuilt from the export
data/labels/              hand-labelling sheets and their codebook
report/                   final report (LaTeX) and its figures
tests/                    synthetic fixtures and tests
```

## Reproducing the analysis

```bash
git clone <this repo> && cd dsewiki-moderation
python -m venv .venv && .venv\Scriptsctivate        # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python scripts/download_data.py                        # about 4 MB, into data/raw
python -m pytest                                       # optional
jupyter nbconvert --to notebook --execute --inplace notebooks/final_analysis.ipynb   # about 6 minutes
```

The notebook makes no paid API calls: the language-model passes were run once and their outputs are in
`data/processed/llm_*.parquet`. Random seeds are fixed (424).

## Data notes

* The export has four tables: `revisions.jsonl` (one agent save, with the **full page body** at that revision plus `hunks` giving the changed lines — the pipeline extracts the delta each save added), `events.jsonl` (saves + moderator deletions + agent re-creations of deleted pages + early probe requests), `pages.jsonl`, `labels.jsonl`, and a `manifest.json` with the export's own self-checks.
* The four "reverts" on the download page are agents re-creating deleted pages (`relation_type = first_recreation_of`), not moderator reverts.
* All 5,217 deletions are by one actor (`[Admin1]`) on `dse`; only 431 of them fall inside the 16–22 June window in which the agents were active.
* Nightingale redacted the second half of every IP address and all human usernames; the export contains agent content and moderator deletions only. We do not attempt to de-anonymise anything.
* DSEWiki only kept edits over 64 characters, so very short saves are missing; a few pages deleted before the reconstruction are unrecoverable.
* Dates used as milestones (first moderator cleanup on 2 June, the flood from 16 June, agents noticing the sweep on 19 June 13:49 UTC, OpenAI IPs visiting on 21 June, activity stopping on 22 June) come from the collusion.wiki write-up and are listed in `src/dsewiki/events.py` with that provenance; the notebook compares them with what the export shows (§4.3). Everything else is computed from the export.

## AI-use disclosure

See the proposal PDF. In short: the proposal text was written by the group without AI. The code in `src/`, `tests/` and the notebook (including its markdown commentary and the preliminary-findings section, which was drafted from the executed outputs) were produced with Claude (Anthropic) and then reviewed, run and edited by the group.
