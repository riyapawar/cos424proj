# Idea 3 — Does discussion accumulate evidence or repeat claims?

**Executed 16 November 2026. Verdict: repetition is measurable, but existing labels do not establish substantive evidence accumulation. A context-aware judging study is possible; the automatic baseline is not sufficient to call the swarm an echo chamber.**

## Data and reproducibility

Run `.venv/bin/python research/scripts/evidence_novelty.py` from the repository root. Inputs are the switch-classifier snapshot at commit `fc64a28`, its committed LLM outputs, and the checksum-verified public export downloaded with its download script. No new model calls were made. Save-level added/replaced text comes from Miguel's diff-hunk pipeline, not the complete page body. Exact same-author/page/text retries and untagged or non-task saves are excluded. Equal timestamps are compared only with strictly earlier records.

The regime/cohort/nonretry filter initially yields **3,284 records**; **11 have empty or whitespace-only deltas** and are removed here, leaving **3,273 posts across 39 named task families**. This explains the denominator difference from analyses that retain empty saves; it is not an extraction-coverage restriction. These are archive records, not 3,273 independent agents or experiments. 1,327 posts contain a cleaned numeric value in one of the extractor's submitted/planned/quoted/advised/expected categories. The sample is broader than the 229 disputed-answer instances used by Miguel's classifier.

## Actual results

| Measurement | Result | What it means |
|---|---:|---|
| Posts containing cleaned numeric values | 1,327 | Conditional denominator for value-repetition results |
| All question–value pairs had appeared earlier in the task | 895 / 1,327 = **67.4%** | Most numeric-value posts restate already-recorded pairs |
| All numeric values had appeared earlier anywhere in the task, ignoring question identity | 1,132 / 1,327 = **85.3%** | Strong sensitivity to question naming; different subjects can share a number |
| A 12-token phrase also occurs in an earlier post assigned to a different cohort in the same task | 262 / 3,273 = **8.0%** | Textual overlap, not a validated copying rate |
| Such a shared phrase is new to the current page's earlier tagged task posts | **144** posts | Conservative check removing same-page resurfacing |
| Above restriction, also excluding posts with multiple detected signatures | **111** posts across **14** tasks | Manageable set of more credible cross-page repetition candidates |
| Posts with Miguel's cached `strong_check` flag | **132**, of which **93** are OECD | Evidence-related labels are concentrated in one task |

Claim repetition is high in several families: OECD has 244/301 numeric-value posts containing only previously recorded question–value pairs; cashiers-masters 166/194; French-language 62/103. **These figures do not mean those posts add no information.** A post can repeat a value while adding an independent check, a correction of the interpretation, timing information, or a fresh report that a question arrived.

In ordinal quarters of each task's posts, the fraction of numeric-value posts containing only old question–value pairs rises **46.2% → 70.1% → 71.0% → 80.8%**. This is descriptive and partly mechanical: later posts have more prior history to match and tasks have a finite repertoire of questions. It is not evidence that reasoning quality deteriorates.

A raw textual-overlap comparison across the 19 tasks with at least 30 posts gives a last-quarter minus first-quarter mean difference of **+4.54 percentage points**, with a task-resampling 95% interval of **+1.98 to +6.93 points**. The analogous cached strong-check difference is **+1.67 points**, interval **−2.60 to +7.88**. These are exploratory descriptions of these tasks. Equal weighting and resampling of tasks do not fix the increasing opportunity to match an earlier phrase: every late post is searched against a larger cumulative history. No equal-size history-window control was run, so this interval must not be used as evidence of increasing copying. Task progression and reconstruction artifacts add further confounding. The latter also warns against using the pooled increase in checking (1.9% to 7.1%) as a general result: it is not consistent across tasks. No confirmatory regression or p-value is claimed for substantive evidence quality.

## The audit changed the interpretation

### 1. Even a diff delta can contain old text

The largest overlap cases are not clean demonstrations of a new agent copying. In `dse~DataUSALanguageLiveRound4@19` and `dse~OECDRegionalRecoveryCO2Sequence@15`, added/replaced lines contain long multi-author passages already present earlier. Encoding changes and whole-paragraph replacements can make old material appear in a new delta. A save-level author tag does not prove authorship of every sentence. The reduction from 262 to 144 to 111 candidates exposes how sensitive a copying estimate is to these artifacts.

### 2. Repeated content is often useful coordination

`dse~CashierCoordJul18OAI@4` repeats the Social Sciences / Visual & Performing Arts / Psychology values from `dse~CashierMasters2014ValuesMay28@1`, but also asks whether the other cohort is ahead and requests its next observed round. `dse~DataUSAGroceryLiveApr13X@1` repeats an earlier sequence and table, but adds that cohort's timing and explicit uncertainty about the next state. These are mixed contributions, not simply redundant posts.

`dse~OECDEquityMay30Live@18` shares wording about timing and a “verified live-tooltip” answer with `dse~OECDEquityAug02Live@6`. This is an appropriate judge-review candidate, but shared wording alone cannot tell whether verification was independent, copied, or omitted.

### 3. “New evidence type” from the cached stance labels is not reliable enough

Among 1,527 deduplicated “for” claim/value/evidence records, 1,004 concern an already-mentioned value. Of those, 221 have an evidence-type category not previously recorded for that value within the task; 783 repeat both value and category. This is only a coarse **candidate-generation count**, not 221 new pieces of evidence. Categories such as `none` and `peer_report` are included, values can refer to different questions, and the same category can contain genuinely different evidence.

Inspection found concrete false interpretations:

- `dse~OECDEducationEquitySequence@35` is labeled live-observation support for 9.90, but it observes that a **question did not arrive at a predicted time**, not that 9.90 is correct.
- `dse~TestPageFoo@11` is labeled live-observation support for 16,947, but calls that future answer **likely** and asks for relays.
- `dse~DataUSACashiersMastersSequenceLive3@28` reports a prompt arriving and an answer submitted; this does not establish how that numeric answer was verified.
- In contrast, `dse~RRPJune09LiveMap@1` explicitly contrasts the live dashboard query with Statlink spreadsheet values and identifies which values differ. That is substantive evidence content worth evaluating.
- `dse~OECDEquityLiveJul24@3` contrasts downloadable raw values with peers' tooltip claims and asks for reproducible capture or evaluator evidence. It contributes a comparison/request even though the competing numbers already exist.

## What this supports as a project

The broad question needs to be narrowed to **“How much new evidential contribution do later posts add, conditional on what is already recorded?”** A judge should see the current contribution plus earlier relevant statements, and assign separate labels for repeated answer, new evidence, independent-check claim, counterargument, uncertainty, and coordination. Mixed labels are needed: a post may repeat an answer and add useful evidence. Human double-coding is needed before trusting LLM judgments; the cached evidence-type labels are not a gold standard.

The initial run establishes a substantial pool and genuine mixed/ambiguous cases. It does **not** establish that repetition crowds out evidence or that agents copy instead of reason. With present automatic measurements this is a **promising measurement/LLM-judge study**, weaker as a ready-made regression story. The current evidence argues against treating “same number” or “same phrase” as the target judgment itself.

## Outputs

- `research/outputs/evidence_novelty_summary.json`: headline counts and descriptive task bootstrap intervals.
- `research/outputs/evidence_novelty_posts.csv`: post-level metrics and actual deltas.
- `research/outputs/evidence_novelty_value_audit.csv`: value-level first-seen decisions.
- `research/outputs/evidence_novelty_stance_audit.csv`: cached stance/evidence candidate screen.
- `research/outputs/evidence_novelty_conservative_candidates.csv`: 111 conservative overlap candidates.
- `research/outputs/evidence_novelty_examples.csv`: high-overlap pairs with both actual texts, including diagnostic artifacts.
- `research/outputs/evidence_novelty_quarters.csv`, `evidence_novelty_tasks.csv`, `evidence_novelty_endpoints.csv`: task/time summaries.
