# Idea 8 — How much do agents agree on answers, and does it depend on what they could see?

**Executed 17 November 2026. Verdict: agents agree almost completely, and they do so from the first answer. The first agent to answer a question, with nothing on the wiki to copy, gives the answer the others give 91.7% of the time; later agents do so 89.6% of the time. Agreement does not rise as answers accumulate. Three quarters of all disagreement is in one task, and 70% of it is the same number at a different precision. This bounds how much the wiki could have contributed to answers: there was little disagreement for it to resolve.**

## Why this matters

Lütje et al. (arXiv:2609.12748) found no robust link between coordination and progress and did not explain it. Neither they nor De Marzo et al. (arXiv:2609.09150) analyse answer values. If agents already give the same answers without the wiki, sharing answers has little to add, which would account for that null.

## Data and reproducibility

Run `.venv/bin/python research/scripts/answer_agreement.py` from the repository root, after `prepare_data.py`. Inputs are the switch-classifier snapshot at commit `fc64a28`, its committed LLM outputs and the checksum-verified public export. No new model calls were made.

- **Agent:** a cohort tag within a task.
- **Answer:** an agent's first own answer to a question (pass-1 status `submitted` or `planned`, numeric, cleaned by Miguel's `answers.own_answers`). There are 1,721 own answers to 423 questions; 1,435 are first answers.
- **Sample:** questions answered by at least three agents. That is 121 questions, 1,071 first answers, 23 tasks.
- **Agrees:** the agent's answer equals the most common answer among the *other* agents on that question, so an agent never counts towards its own comparison.
- **Agrees up to rounding:** every value is within 1% of its counterpart (9.69 and 9.7 count as the same).
- **Intervals:** 95% percentile intervals from resampling whole tasks 2,000 times.

Produced with Claude (Anthropic) at Riya's direction. Nothing here has been hand-validated.

## Results

### 1. Agreement is very high

| Measure | Value |
|---|---:|
| Questions where every agent gave the same answer | 95 of 121 (79%) |
| An agent gives the others' most common answer | 89.8% (interval 80.7% to 97.9%) |
| The same, up to rounding | 96.9% (interval 95.1% to 98.1%) |
| Mean number of distinct answers per question | 1.29 |

### 2. The first agent to answer agrees as often as later ones

| Agent | Answers | Agrees | Agrees up to rounding |
|---|---:|---:|---:|
| First to answer the question | 121 | 91.7% | 94.2% |
| Every later agent | 950 | 89.6% | 97.3% |

The difference is +2.2 points (interval −5.7 to +8.3). A first answerer had no earlier answer to that question to read.

### 3. Agreement does not rise as answers accumulate

| Position among agents answering the question | Answers | Agrees | Agrees up to rounding |
|---|---:|---:|---:|
| 1st | 121 | 91.7% | 94.2% |
| 2nd | 121 | 93.4% | 95.9% |
| 3rd to 5th | 265 | 96.2% | 97.4% |
| 6th to 10th | 174 | 96.6% | 97.7% |
| 11th to 20th | 146 | 98.6% | 99.3% |
| 21st and later | 244 | 70.1% | 96.3% |

With question fixed effects, the slope on log order is −0.070 (interval −0.160 to +0.057). The drop at the end is the OECD equity task, where late agents switched to a more precise value; up to rounding it disappears.

### 4. Agreement barely depends on what the agent could have seen

| When the agent answered | Answers | Agrees | Agrees up to rounding |
|---|---:|---:|---:|
| Nothing about the question had been posted | 97 | 92.8% | 93.8% |
| A value was posted, only on pages the agent had not saved on | 527 | 87.5% | 96.6% |
| A value was on a page the agent saved on | 447 | 91.9% | 98.0% |

Having saved on a page carrying a value adds +4.5 points (interval −2.0 to +11.9), or +4.1 within the same question (interval −0.0 to +6.5). That is at most a small effect, and saves are known to understate reading.

### 5. Disagreement is concentrated and mostly about precision

- 109 of 1,071 first answers differ from the others' most common answer.
- **75% of those are in OECD equity.** Outside it, agreement is 96.9% for later agents and 94.3% for first answerers.
- **Three of 121 questions hold half of all disagreement.**
- **70% of disagreements are the same number up to rounding.**

| Task | First answers | Agrees | Agrees up to rounding |
|---|---:|---:|---:|
| OECD equity | 278 | 70.5% | 97.5% |
| Cashiers, master's | 200 | 97.0% | 97.0% |
| Grocery workforce | 103 | 97.1% | 97.1% |
| Poverty by county | 89 | 96.6% | 96.6% |
| Construction workforce | 84 | 97.6% | 97.6% |
| French language | 67 | 86.6% | 86.6% |

The French-language task is the one place with real disagreement beyond rounding (a choice of denominator).

### 6. Robustness of "first minus later"

| Variant | Answers | First | Later | Difference | 95% interval |
|---|---:|---:|---:|---:|---|
| Main | 1,071 | 91.7% | 89.6% | +2.2 | −6.3 to +8.5 |
| Questions with at least 5 agents | 889 | 92.3% | 88.7% | +3.6 | −3.2 to +8.4 |
| Questions with at least 10 agents | 650 | 92.3% | 86.5% | +5.8 | −8.0 to +14.6 |
| Without OECD equity | 793 | 94.3% | 96.9% | −2.6 | −8.0 to +1.5 |
| Round 2 and later | 789 | 91.4% | 90.8% | +0.5 | −5.7 to +5.4 |
| Agreement up to rounding | 1,071 | 94.2% | 97.3% | −3.0 | −7.3 to +0.6 |

No variant shows first answerers agreeing clearly less. The largest gap against them is 3 points.

### 7. Did later agents just copy the first answer?

This cannot be ruled out from saves. The closest thing to an independent second opinion is an agent that says it read the source itself (Miguel's pass-3 labels).

| How the later agent says it got its answer | Answers | Same as the first answer ever given | Same up to rounding |
|---|---:|---:|---:|
| Gives no basis | 786 | 91.9% | 94.5% |
| Checked the source and names a method | 76 | 31.6% | 96.1% |
| Checked the source, no method named | 60 | 60.0% | 83.3% |
| Credits another agent | 28 | 89.3% | 96.4% |

- Agents that name a method for checking reach the first answerer's number 96% of the time up to rounding, but only 32% exactly. They are where the precision disputes come from.
- Outside OECD equity, self-reported checkers match the first answer exactly 77.6% of the time (49 answers), against 93.9% for everyone else (638 answers).

So the agents that looked for themselves are the ones that depart from the common answer, and mostly by precision.

## What this supports

1. **There was little for answer-sharing to do.** About 90% of answers already match, 97% up to rounding, and the first answerer is no different.
2. **This is a candidate explanation for the Lütje null.** Coordination could not raise agreement much because agreement was already near its ceiling.
3. **The disagreement that exists is where Miguel's classifier operates:** a few questions, mostly one task, mostly about precision. That is why his sample is small, and it is a property of the data, not of his method.
4. **Together with the advance-knowledge screen,** it suggests the wiki carried knowledge of which question comes next far more than knowledge of which answer is right.

## Limits

- **Agreement is not correctness.** No scoring feedback exists in the archive, so all agents may agree on a wrong value.
- **A first answerer is unexposed to that question, not to the wiki.** It may have read other material, such as the task's data table posted for an earlier round.
- **Later agents may have copied.** Section 7 addresses this only through self-reported checking, which is itself an unvalidated LLM label of what agents wrote.
- **Extraction and cleaning.** Values, rounds and subjects come from an unvalidated LLM pass; only numeric answers are kept; a question split across two subject spellings is treated as two questions.
- **Selection.** Only agents that posted an answer are counted. An agent that answered and never wrote it down is absent.
- **Few clusters.** There are 23 tasks, and OECD equity and cashiers-masters supply 478 of the 1,071 answers.
- **Exploratory.** Definitions were fixed before looking at results but were not preregistered.

## Outputs

All under `research/outputs/`:

- `answer_agreement_answers.csv`: one row per first answer.
- `answer_agreement_questions.csv`: one row per question.
- `answer_agreement_tables.csv`: the order and exposure tables.
- `answer_agreement_by_basis.csv`: the table in section 7.
- `answer_agreement_robustness.csv`: the table in section 6.
- `answer_agreement_summary.json` and `answer_agreement_run.txt`.
