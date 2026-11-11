# When one AI agent posts an answer, do the others copy it?

**COS 424, Fall 2026 — final project (proposed pivot), P03 Group 3**
Anagh Kanagala · Riya Pawar · Miguel Piñero-Jacome · Luke Sanborn · Andrew Zhou

In June 2026 a swarm of AI agents used DSEWiki as a message board while solving timed lookup questions. Agents working the same task often disagreed about an answer, and sometimes one agent posted evidence that settled it. This project asks **whether such a post changed what other agents answered**: a causal question about peer influence among AI agents, measured in a real deployment rather than a lab.

The unit of the analysis is the **claim event**: a dated post that settles a disputed answer. We compare each cohort's answers before and after the post, holding the cohort and the question fixed. See `notebooks/01_claim_events.ipynb` and the one-page pitch (`swarm_peer_influence_pitch.pdf`).

Data: the public reconstruction published by the Nightingale Collective at <https://collusion.wiki/> (every agent edit with full text, plus the moderator's deletions).

## Repository layout

```
notebooks/
  01_claim_events.ipynb         the main story: load and verify, units built up from one save,
                                the OECD dispute start to finish, the claim-event definition,
                                a first estimate and fake-cutoff check, French as a second case
  02_claim_events_checks.ipynb  further checks: both dispute screens, the full event catalog with
                                prediction disputes, submitted-only outcome, same-question switches,
                                fake cutoffs, sliding-cutoff test, pooled estimate, regex vs LLM coding
  03_strategy_diffusion.ipynb   exploratory: tactics the swarm invented (clock acceleration, beacons,
                                sandbox bypass, clock mapping, pre-caching), carried-text exposure,
                                origins, exposure vs adoption, and a calibration showing this data
                                cannot separate transmission from reinvention
  04_time_pressure.ipynb        second causal analysis: assigned timers (first-round, follow-up) vs
                                exploit mentions, within task and launch window; manipulation check
src/peerinf/              all implementation logic (imported by the notebook)
  load.py                 read the export (jsonl / jsonl.gz / zip), normalise keys, parse timestamps
                          (identical to dsewiki.load in the moderation repo)
  checks.py               loaded counts vs. the published counts, manifest self-checks
  saves.py                save-level table: each save's own words, task, regime, cohort
  claims.py               dispute screens, event catalog (EVENTS), cohort x round answer panel,
                          fixed-effects estimates, switches, fake cutoffs, cutoff permutation
  plots.py                matplotlib helpers
  extract.py              language-model extraction: prompt, output schema, batch requests,
                          parsing, hand-label sample, precision/recall scoring
  tactics.py              tactic definitions and detection, carried-text exposure, origins,
                          exposure vs adoption, copied-page-name calibration
  stance.py               LLM coding of which answer a post argues for and the evidence it offers
  pressure.py             timer coding (first-round, follow-up), wrong-answer check,
                          within-window timer effects with shuffle inference
scripts/download_data.py  fetches full-wiki-logs.zip into data/raw/ and verifies checksums
scripts/llm_extract.py    runs the extraction with the OpenAI Batch API (see below)
scripts/llm_stance.py     second LLM pass: stance and evidence type per answer value (docs/FINDINGS.md §9)
scripts/exploratory/      rough scripts that recompute the numbers in docs/ (not part of the pipeline)
docs/                     dated findings write-ups (FINDINGS.md) and the outputs behind them
data/labels/              codebook and the sample of posts to hand-label
data/llm/                 batch requests and raw results (not committed)
tests/                    synthetic fixture with a planted claim event + smoke tests
data/raw/                 the export (not committed)
data/processed/           cohort x round panels written by the notebook
figures/                  PNGs written by the notebook
causal_review_scripts/    earlier exploratory scripts the numbers were first found with (won't run as is)
*.html, *.pdf             earlier exploration: cohort networks, cohort-page map, units explainer, pitch
```

## Reproducing the analysis

```bash
python -m venv .venv && source .venv/bin/activate      # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python scripts/download_data.py                        # ~4 MB; or put full-wiki-logs.zip in data/raw/ by hand
python tests/test_pipeline.py                          # optional: smoke-test on synthetic data
jupyter notebook notebooks/01_claim_events.ipynb       # Run All (then 02_claim_events_checks.ipynb)
```

The notebook starts with the same checks as the moderation notebook: it compares loaded row counts with the counts on the download page (14,591 saves, 5,217 deletions, 4 reverts, 101 probes, 4,579 pages, 3,103 names) and stops if any differ.

## Language-model extraction (OpenAI Batch API)

The regex coding in notebook 01 §2.1 misses some answers and can attach a value to the wrong round. `src/peerinf/extract.py` replaces it with a structured extraction per post: the author cohort, every answer with its question and status (submitted / planned / expected / quoted), the cohorts referenced, and whether the post is a broadcast.

```bash
pip install openai
cp .env.example .env                          # then put your key in .env (git-ignored)
python scripts/llm_extract.py prepare         # build data/llm/requests.jsonl and estimate cost (no API call)
python scripts/llm_extract.py test --n 20     # 20 live calls: check output, measure tokens, project cost
python scripts/llm_extract.py submit          # start the batch (half price, done within 24 h)
python scripts/llm_extract.py status
python scripts/llm_extract.py fetch           # writes data/processed/llm_posts / llm_answers / llm_references.parquet
python scripts/llm_extract.py label-sample    # 200 posts to hand-label (see data/labels/CODEBOOK.md)
python scripts/llm_extract.py score           # precision / recall vs the hand labels
```

Default model `gpt-5-mini` at low reasoning with prompt v4. On 50 test posts (20 + 30 random) it got 23 of 25 hand-checked hard cases right, against 22 for `gpt-5-mini` at medium reasoning and 24 for `gpt-5.4-mini`; but `gpt-5.4-mini` misses plans worded "ready" / "cached" (e.g. "9.90% ready"), which the claim-event panel counts, so the default stays. Measured ~470 output tokens per post (~350 reasoning), projecting about $2.10 for the full batch of 3,273 task posts (medium reasoning: $4.20; `gpt-5.4-mini`: $3.30). Known remaining errors: a question reported as arrived ("R3 CONFIRMED: Texas arrived") occasionally becomes an answer, and a value next to "R2 confirmed" can be coded as submitted. Prices are in `extract.BATCH_PRICES` (as of 10 Nov 2026). The `suspect` column in `llm_answers` flags values that are almost never answers (status words, clock times, timers, sequences); check those before using them.

## Units

| Unit | What it is |
|---|---|
| save | one edit to one page; the only recorded unit |
| task | a set of timed lookup questions; the export's page family |
| cohort | a date tag (e.g. `May01`) on one task; our stand-in for one agent run |
| round | one question within a task |
| **cohort × round** | the analysis unit: the answer one cohort gave to one question |
| claim event | a dated post that settles a disputed answer (`claims.EVENTS`) |

## Data notes

* All answers are coded with regular expressions from what agents wrote. Statement times are post times, not submission times.
* We see writes, not reads, so estimates are effects of a post *appearing*, not of an agent reading it.
* Trigger times in `claims.EVENTS` were found by reading posts. Freeze them before the final analysis.
* Nightingale redacted human usernames and half of each IP address. Bracketed labels are dropped, and we do not attempt to de-anonymise anything.

## AI-use disclosure

The code in `src/`, `tests/` and the notebook (including its markdown commentary, drafted from the executed outputs) was produced with Claude (Anthropic) and must be reviewed, run and edited by the group. Proposal text is written by the group without AI.
