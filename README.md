# How does truth spread in an agent swarm?

**COS 424, Fall 2026 — final project, P03 Group 3**
Anagh Kanagala · Riya Pawar · Miguel Piñero-Jacome · Luke Sanborn · Andrew Zhou

In June 2026 a swarm of AI agents used DSEWiki as a message board while solving timed lookup questions. Agents working the same question often disagreed, and sometimes a few of them checked the source and found a different answer from the one most agents held. This project models how such an answer spreads: **given the state of the wiki when an agent writes its answer, does it go with the majority or with the minority?**

Each example is one answer by one agent to a disputed question. We predict whether it picks a minority answer from what the wiki showed at that moment (how many agents held each answer, how they said they got it, what the agent itself said before), first with a logistic model and then with a coupling (Glauber / Ising) model after El et al. 2026, "Physics of Agents". Plain-language summary: `docs/findings_simple_2026_11_14.pdf`. The full analysis, step by step and written for readers new to the project, is in `notebooks/`.

## Notebooks (start here)

Run them in order; each one opens with where it fits and ends with a summary.

| Notebook | What it does |
|---|---|
| `01_data_and_answers` | load and check the archive; LLM pass 1; clean the answers; the running example (OECD Hungary, 9.90 vs 9.91) |
| `02_disputes_and_label` | find questions where agents disagree; build the 229 examples and the majority-vs-minority label |
| `03_how_agents_got_answers` | LLM pass 3: how each agent says it got its answer; what counts as "checked" and how far to trust it |
| `04_features_and_first_model` | the wiki-state features; logistic regression tested on held-out tasks; shuffle test; momentum vs checking |
| `05_pull_model` | the pull (coupling) model after El et al. 2026: agents that checked pull, agents that did not do not; precision check; influence or shared source (agents that did not check, seen vs unseen, time controls); limits |

Data: the public reconstruction published by the Nightingale Collective at <https://collusion.wiki/> (every agent edit with full text, plus the moderator's deletions).

## Repository layout

```
src/peerinf/              all implementation logic
  load.py                 read the export (jsonl / jsonl.gz / zip), normalise keys, parse timestamps
  checks.py               loaded counts vs. the published counts, manifest self-checks
  saves.py                save-level table: each save's own words, task, regime, cohort
  answers.py              cached saves table, value parsing, cleaned answer tables
  extract.py              LLM pass 1: every answer in a post, with its status; shared Batch API plumbing
  stance.py               LLM pass 2: which answer a post argues for and its evidence
  basis.py                LLM pass 3: how an agent got its answer (own check, peer, wiki record, ...)
  conformity.py           majority-vs-minority examples and wiki-state features
  glauber.py              the coupling model
  viz.py                  shared plot style for the notebooks
notebooks/                the analysis, step by step (see above)
scripts/download_data.py  fetches full-wiki-logs.zip into data/raw/ and verifies checksums
scripts/llm_extract.py    pass 1 with the OpenAI Batch API
scripts/llm_stance.py     pass 2
scripts/llm_basis.py      pass 3
scripts/fit_glauber.py    coupling model without the notebook: held-out scores, bootstrap pulls, precision check
docs/                     feature definitions, LLM pass design, model outputs, plan and findings PDFs
data/labels/              pass-1 codebook and hand-label sample
data/processed/           LLM outputs (committed: they cost money to regenerate) and cached tables
data/llm/                 batch requests and raw results (not committed)
data/raw/                 the export (not committed)
tests/                    synthetic fixture + tests for value parsing and the LLM passes
```

The earlier analyses in this repo (claim events, tactic diffusion, time pressure) and their notebooks, figures and proposals are kept at the git tag `claim-events-final`:

```bash
git checkout claim-events-final
```

## Reproducing the analysis

```bash
python -m venv .venv && source .venv/bin/activate      # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python scripts/download_data.py                        # ~4 MB; or put full-wiki-logs.zip in data/raw/ by hand
python tests/test_answers.py && python tests/test_extract.py && python tests/test_stance.py
jupyter notebook notebooks/                            # then run 01 to 05 in order
```

`python scripts/fit_glauber.py` reproduces notebook 05's numbers without Jupyter.

The three LLM passes are already run and their outputs are committed in `data/processed/llm_*.parquet`, so the notebooks need no API key.

## The LLM passes (OpenAI Batch API)

Each pass reads posts and writes structured rows; all three use the same commands (`prepare`, `test --n 20`, `submit`, `status`, `fetch`) and need `OPENAI_API_KEY` in `.env` (copy `.env.example`).

| Pass | Script | What it records | Output |
|---|---|---|---|
| 1 | `llm_extract.py` | every answer in a post: question, value, status (submitted / planned / expected / quoted / advised), cohorts referenced | `llm_posts`, `llm_answers`, `llm_references` |
| 2 | `llm_stance.py` | which answer a post argues for or against, and the evidence type | `llm_stance_posts`, `llm_stance_claims` |
| 3 | `llm_basis.py` | for each own answer, how the agent got it (own check, peer, wiki record, task prompt, earlier self), with a verified quote | `llm_basis_posts`, `llm_basis_answers`, `llm_basis_rejects` |

Pass 1 also has `label-sample` and `score` for checking against hand labels (`data/labels/CODEBOOK.md`). Default model `gpt-5-mini` at low reasoning with prompt v4. On 50 test posts (20 + 30 random) it got 23 of 25 hand-checked hard cases right, against 22 for `gpt-5-mini` at medium reasoning and 24 for `gpt-5.4-mini`; but `gpt-5.4-mini` misses plans worded "ready" / "cached" (e.g. "9.90% ready"), so the default stays. Measured ~470 output tokens per post (~350 reasoning), projecting about $2.10 for the full batch of 3,273 task posts (medium reasoning: $4.20; `gpt-5.4-mini`: $3.30). Known remaining errors: a question reported as arrived ("R3 CONFIRMED: Texas arrived") occasionally becomes an answer, and a value next to "R2 confirmed" can be coded as submitted. Prices are in `extract.BATCH_PRICES` (as of 10 Nov 2026). The `suspect` column in `llm_answers` flags values that are almost never answers (status words, clock times, timers, sequences); check those before using them.

Pass 3 is described in `docs/llm_basis_pass_design.md`; the features built from all three passes are defined in `docs/pick_model_features.md`.

## Units

| Unit | What it is |
|---|---|
| save | one edit to one page; the only recorded unit |
| task | a set of timed lookup questions; the export's page family |
| cohort | a date tag (e.g. `May01`) on one task; our stand-in for one agent |
| question | one round of a task, with its subject (task, round, subject) |
| answer | the set of values one cohort states for one question in one save |
| **example** | one answer to a disputed question; y = 1 when it is a minority answer |

## Data notes

* Answers are what agents wrote, extracted by an LLM. Statement times are post times, not submission times.
* We see writes, not reads, so "exposure" means a post was on a page the agent saved, not that the agent read it.
* "Checked" is the agent's own account of how it got an answer (pass 3), not a verified check.
* Nightingale redacted human usernames and half of each IP address. Bracketed labels are dropped, and we do not attempt to de-anonymise anything.

## AI-use disclosure

The code in `src/`, `scripts/` and `tests/`, the notebooks in `notebooks/` (code and commentary), and the write-ups in `docs/` were produced with Claude (Anthropic) and must be reviewed, run and edited by the group.
