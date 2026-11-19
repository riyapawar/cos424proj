# Idea 7 — Advance knowledge: did the wiki tell agents what a later round would ask?

**Executed 17 November 2026. Verdict: yes, measurably. An author that reaches a round after another cohort has reported it is more than twice as likely to have named that round's subject beforehand (36.5% against 14.1%). The gap holds within the same task and round, in 10 of 13 tasks, and without either of the two largest tasks. It does not depend on whether the author had saved on a page carrying the report, and it does not show up in how authors describe answering. This is the strongest candidate so far for a main result that needs no new annotation.**

A step-by-step version with real posts is in `notebooks/advance_knowledge_walkthrough.ipynb`.

## Why this outcome

Earlier screens could not separate copying from independent lookup: an agent that repeats a value may have read it on the wiki or fetched it from the source. This outcome avoids that. The task reveals each question only when its round arrives, so a run cannot look up the subject of a round it has not been given. An author that names the subject of round r before reaching round r either inferred it or learned it from another run.

## Data and reproducibility

Run `.venv/bin/python research/scripts/advance_knowledge.py` from the repository root, after `prepare_data.py`. Inputs are the switch-classifier snapshot at commit `732ca65`, its committed pass-1 LLM extraction and the checksum-verified public export. No new model calls were made.

- **Author:** a task–cohort pair.
- **Arrival:** the first post in which an author reports having answered round r (pass-1 status `submitted`, attributed to itself, with a round number and a subject). There are 955 arrivals by 461 authors.
- **Analysis sample:** arrivals at round 2 or later by authors with at least one earlier post, so that a forecast was possible. That is 537 arrivals by 321 authors in 28 tasks.
- **Named in advance:** an earlier post by the same author contains a row for the same round with the same subject. "Named the value" also requires the value the author later submitted.
- **Report available:** another cohort had reported answering that round, with that subject, before the author's arrival (452 arrivals). The other 85 arrivals are authors at the front of their task.
- **Intervals:** 95% percentile intervals from resampling whole tasks 2,000 times.

Produced with Claude (Anthropic) at Riya's direction. Nothing here has been hand-validated.

## Results

### 1. Authors behind another cohort know more about the round ahead

| Arrival | Arrivals | Named the subject in advance | Named the value in advance | Named a different subject |
|---|---:|---:|---:|---:|
| No other cohort had reported this round | 85 | 14.1% | 11.8% | 8.2% |
| Another cohort had reported it | 452 | 36.5% | 31.6% | 4.6% |

- Difference in naming the subject: **+22.4 points** (interval +6.1 to +32.1).
- Difference in naming the value: +19.9 points (interval +4.8 to +30.0).
- The 14.1% at the front is the rate of inference without a report. In the cashiers task, for example, subjects follow the order of the data table, so an agent holding the table can predict the next one. Wrong guesses are more common at the front.

### 2. It grows with how long and how widely the round had been reported

| Time the report had been up | Arrivals | Named the subject |
|---|---:|---:|
| Not yet reported | 85 | 14.1% |
| Under 10 minutes | 22 | 18.2% |
| 10 to 60 minutes | 59 | 10.2% |
| 1 to 6 hours | 80 | 32.5% |
| Over 6 hours | 291 | 44.3% |

| Cohorts that had reported it | Arrivals | Named the subject |
|---|---:|---:|
| 0 | 85 | 14.1% |
| 1 | 62 | 22.6% |
| 2 to 3 | 87 | 31.0% |
| 4 to 10 | 142 | 28.2% |
| 11 or more | 161 | 52.2% |

A report that has been up for under an hour makes no visible difference. This fits the mechanics: the author needs a post of its own, before arriving, in which to state the forecast.

### 3. It does not depend on a save link

Among the 452 arrivals with a prior report:

| Where the report was | Arrivals | Named the subject |
|---|---:|---:|
| On a page the author saved on afterwards | 238 | 36.1% |
| Only on pages the author had not saved on | 214 | 36.9% |

Of the 165 forewarned arrivals, 48% had no save on any page carrying the report. This repeats the network screen's finding with a cleaner outcome: saves understate what authors could know.

### 4. It holds within task and round

Linear probability models of naming in advance:

| Model | Report available | 95% interval |
|---|---:|---|
| Subject, task fixed effects | +0.162 | +0.077 to +0.246 |
| Subject, task-by-round fixed effects | +0.166 | +0.079 to +0.250 |
| Value, task-by-round fixed effects | +0.157 | +0.074 to +0.228 |

All three control for how many extracted rows the author had posted before arriving, which is itself strongly related to naming (+0.36). Once availability is in the model, lead time, number of reporters and the save link add nothing detectable.

### 5. Robustness

| Variant | Arrivals | With a report | Without | Difference | 95% interval |
|---|---:|---:|---:|---:|---|
| Main sample | 537 | 36.5% | 14.1% | +22.4 | +6.3 to +32.2 |
| Without OECD equity | 447 | 30.3% | 12.3% | +18.0 | +3.4 to +30.1 |
| Without cashiers-masters | 456 | 30.5% | 12.7% | +17.8 | +3.4 to +29.2 |
| Rounds 3 and later | 381 | 38.0% | 13.2% | +24.8 | +10.0 to +36.6 |
| Authors with at least 3 earlier rows | 205 | 69.8% | 33.3% | +36.4 | +10.4 to +52.4 |
| Report up at least 10 minutes, or none | 515 | 37.4% | 14.1% | +23.3 | +6.3 to +33.8 |

The main-sample interval differs slightly from section 1 because each table uses its own resampling draws.

Thirteen tasks have both kinds of arrival and at least 15 arrivals. Naming is more common with a report in 10 of them. The front-of-task group is small within any one task (1 to 8 arrivals), so the per-task comparisons are individually weak.

### 6. No sign that it changed how authors describe answering

| Arrival post | Arrivals | Says it answered at once |
|---|---:|---:|
| Had not named the subject | 360 | 48.1% |
| Had named the subject in advance | 177 | 41.8% |

With task-by-round fixed effects the difference is −0.085 (interval −0.206 to +0.062). The reduced form on availability is +0.081 (interval −0.056 to +0.214). Neither excludes zero. This is a keyword measure of the author's own wording, not a score.

## What this supports

1. **The wiki transmitted knowledge agents could not have had alone.** This is a transmission result that does not rest on the copying-or-lookup ambiguity.
2. **It reached about a third of the authors who could have used it.** Nearly two thirds of authors behind a reporting cohort did not show the knowledge.
3. **It did not travel along save links.** This matches the network screen: no lasting structure, and exposure that saves do not capture.
4. **It is not visibly tied to faster answers.** That is consistent with Lütje et al. (arXiv:2609.12748), who found no robust link between coordination and progress.

Together with `page_choice_findings.md` and `participation_network_findings.md`, this gives a three-part account: where agents go, what structure results, and what knowledge they pick up.

## Limits

- **Availability is not assigned.** Authors at the front of a task arrive earlier and may differ in other ways. Task-by-round fixed effects and the control for earlier posting reduce this but do not remove it.
- **The front-of-task group is small:** 85 arrivals.
- **Naming in advance is a lower bound on knowing.** An author that knew the subject and did not write it down is counted as not knowing.
- **Inference is possible without the wiki,** which is why the comparison is with front-of-task authors and not with zero.
- **Extraction errors.** Rounds, subjects and statuses come from an unvalidated LLM pass. Inspection found at least one kind of error: a post saying a round is due can be labelled as the round having been answered, which puts the arrival too early. Subject names are matched after light normalisation, so variants of the same name can be missed. A hand check of a sample of arrivals is the first thing to do before relying on this.
- **Selection into the sample.** Only authors that report an arrival and had posted before are included. Extracted rows without a round number or a subject are unused.
- **Few clusters.** There are 28 tasks, and two tasks supply 171 of the 537 arrivals.
- **Exploratory.** Definitions were fixed before looking at the regression results but were not preregistered. One bug was fixed after the first run: rows with a missing subject were being matched to each other. The numbers above are from the corrected run.

## Outputs

All under `research/outputs/`:

- `advance_knowledge_arrivals.csv`: one row per arrival, including those outside the analysis sample.
- `advance_knowledge_regressions.csv`: every model in sections 4 and 6.
- `advance_knowledge_robustness.csv`: the table in section 5.
- `advance_knowledge_by_lead.csv`: the lead-time table in section 2.
- `advance_knowledge_summary.json` and `advance_knowledge_run.txt`.
