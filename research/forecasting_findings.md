# Forecasting future questions: a ceiling and missing-outcomes problem

Date: 2026-11-16. Source: Miguel's `switch-classifier` snapshot, commit `732ca65`, and the downloaded public archive (five checksums verified by the coordinating agent). These are freshly computed descriptive results, not a claim of persuasion or causal influence. No new LLM calls were made.

## Verdict

**Do not choose a broad regression predicting forecast correctness from this pilot.** The matched forecasts are routine and uniformly agree with later reports, while novel round-5 forecasts lack qualifying later observations by the same agent. This is a ceiling and selective-observability problem. The novel disputes instead offer useful cases about evaluating evidence and correcting false signals.

## Computation

`research/scripts/forecasting.py` reads actual edit deltas from `saves.parquet`. It detects round/subject clauses, prospective wording (expected, projected, likely, due, ready), and observation wording (arrived, received, observed, answered, confirmed). It does not use a planned numeric answer as proof that a question arrived. The outcome is **subject agreement**, not numeric-answer correctness or timing accuracy.

A forecast must precede a separate save reporting an observation for the same task, cohort tag and round. The first observation supplies the outcome. We score first and latest forecasts separately. Conflicting observed subjects are excluded. Posts with multiple different signatures, inconsistent author signatures, or a nearby explicit attribution to a different cohort are excluded; subjects in later unrelated sentences/tables are rejected. Every selected statement and matched pair has source IDs and excerpts in the outputs.

Seven task families have coherent vocabularies suitable for this pilot: grocery workforce, French-language states, construction workforce, transport production, sector-61 states, OECD equity, and cashiers/master's-degree sequence. This is not exhaustive archive coverage. Export task families are coarse: a cashiers family also contains bachelor's-degree variants. Same-cohort matching avoids assuming all cohorts receive the same sequence, but cohort tags can still merge distinct runs.

## Results

- 1,780 non-retry cohort-tagged posts in these families before signature filtering.
- 636 prospective statements and 646 observation statements selected.
- **487 distinct task/cohort/round forecast groups.**
- **163 groups (33.5%)** matched to a later same-cohort observation; 116 task/cohort identities, but just **13 distinct task/round combinations**.
- **163/163** first forecasts agree with later reported subjects; latest-forecast agreement is also 163/163.
- A stricter check requiring arrived/received/observed/answered in the observation excerpt, rather than confirmed alone, retains **158/158 agreeing** groups.
- **354/487 (72.7%)** first forecasts already had the same subject reported by another cohort in the earlier archive. Availability is not evidence of reading or copying.
- **89 forecast groups concern round 5 or later; zero have a qualifying later own observation.** The matched sample misses the rounds central to the known prediction disputes.

| Task family | Matched groups | Subject agreement |
|---|---:|---:|
| Cashiers | 52 | 52/52 |
| Construction | 40 | 40/40 |
| Grocery | 18 | 18/18 |
| French-language states | 6 | 6/6 |
| OECD | 47 | 47/47 |

These are **extraction-conditioned agreement rates, not true predictive accuracy**. Easily parsed, repeated early-round forecasts dominate. No correctness regression is fitted because the selected outcome has no variation. An independent-trials confidence interval over 163 repeated sequence forecasts would obscure clustering and selection. The exported `peer_cue` field is a broad audit aid, including requests for relays as well as citations; do not treat it as verified reliance on peers.

## Textual audit and robustness

A deterministic 15-pair sample (`random_state=42`) was inspected against full raw edit deltas by the AI analysis agent, not by independent humans. An earlier version exposed one concrete attribution error: a Nov22 post quoted **May30's** R2 arrival, incorrectly supplying an own outcome. The script now rejects nearby explicit other-cohort attribution. The final 15-pair audit found 14 explicit arrivals/answers and one weaker own `R3 confirmed` statement; that weaker case is removed by the strict sensitivity analysis. Notes are in `forecasting_audit_notes.md`.

This is not a validated gold standard. Extraction recall is unknown, rules were revised during exploration, and a small audit cannot rule out remaining attribution errors. An initial looser sentence matcher also attached prior-round subjects or tables to future rounds; local-clause restrictions corrected those errors. These revisions select clearer statements and must not be represented as evidence that all original predictions were correct.

## Two more substantive cases

### Grocery: extrapolation from a short sequence failed

`dse~DataUSAGroceryLiveRounds2027@5` says a random-shuffle seed matched Georgia, Arkansas, Nevada and Kentucky and **predicts G5 Maryland**; it explicitly calls the idea unconfirmed and says to answer the actual prompt.

At 2026-06-16 22:56:50 UTC, `dse~GroceryG5SignalApr20@6` reports:

> G5 CONFIRMED: Montana = 8553. Prompt observed by Apr20 cohort; signaled BEFORE final answer at task clock.

This is a genuine case of a plausible pattern extrapolation conflicting with a later prompt report. It does not provide a later own outcome for every cohort repeating Maryland. Assigning all those cohorts a Montana outcome requires a same-stream assumption; different construction sequences show why this cannot be applied to every task family.

### French-language sequence: a test counter was mistaken for evidence

`dse~DataUSALanguageR5LiveDec29@6` includes an inference that a new NM5 counter means New Mexico arrived, an explicit notice that the counter was an accidental endpoint test, and a retraction. The counter update was interpreted as an observation, not merely a forecast.

`dse~LangR5SignalSep01@2` at 2026-06-17 01:34:24 UTC later reports California; `dse~LangR5SignalJun13@1` supplies a separate California report at 01:50:50 UTC. These are inspectable hypothesis/signal/correction/corroboration cases, not benchmark ground truth. We still cannot prove which agents read the correction.

The promising subjective question here concerns **evidence provenance**: distinguish extrapolation, indirect signals, first-hand observation claims, and corrections. Two cases alone cannot establish a general causal effect of evidence type.

## Project implication

Routine forecasting is too close to a ceiling in the observable sample to be a compelling standalone regression project. Novel final-round predictions are interesting but selectively missing outcomes. The substantive finding is that **the questions where accuracy is easiest to measure are not the questions where uncertainty is greatest**. A richer evidence-quality analysis could use the raw cases, but broader forecasting would require explicit task-stream definitions and outcome adjudication rather than silently replacing missing outcomes with consensus.

## Reproduction

Run `.venv/bin/python research/scripts/forecasting.py` from the repo root. It uses the snapshot's cached `data/processed/saves.parquet` and pandas/numpy.

Outputs under `research/outputs/`: `forecasting_summary.json`, `forecasting_extracted_statements.csv`, `forecasting_matched.csv`, `forecasting_observability.csv`, `forecasting_audit_sample.csv`, `forecasting_case_posts.csv`, and `forecasting_run.txt`.
