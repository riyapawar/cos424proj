# Majority-vs-minority classifier: how examples and features are built

Code: `src/peerinf/answers.py` (answer cleaning), `src/peerinf/conformity.py` (examples, features),
`notebooks/04_features_and_first_model.ipynb` (models; it replaced `scripts/fit_pick_model.py`, which produced the output files below). Results: `docs/pick_model_2026_11_14_output.txt` (current feature set);
`docs/pick_model_2026_11_13_output.txt` (first pass, before pruning and before the stance and basis features).

## Terms

| Term | Meaning |
|---|---|
| **Agent** | A cohort tag (e.g. `Mar30`), the fake date an agent signs its posts with. |
| **Save** | One wiki edit. Its time `ts` is the archive's write time. |
| **Question** `q` | `task | round | subject`, e.g. `oecd-equity | R2 | hungary`. The subject is lower-cased with punctuation removed. A missing round becomes `-`. |
| **Answer** | What an agent says *it* gave or will give: LLM-extracted values with status `submitted` or `planned` (see `data/labels/CODEBOOK.md`). |
| **Mention** | A value a post puts on the wiki without its author giving it: status `quoted` (read from a data source or table, or another cohort's answer), `advised` or `expected`. A mention is credited to the post's author tag; the extractor's cohort is kept as `source_cohort` (another cohort's tag = relayed from that cohort; empty or the author's own tag = read from a source). |
| **Answer key** | An answer's set of parsed values. Two answers are equal when their keys are equal. |
| **t** | The time of the save being predicted. "Before t" always means strictly before. |
| **A** | The agent making that save. |

## 1. Cleaning the extracted values (`answers.answer_values`)

Starting from `data/processed/llm_answers.parquet`:

1. Drop rows flagged `suspect` (placeholders, timers, status words), rows with no cohort, and saves that are exact retries (`is_repeat`).
2. Split values packed into one string on `;` or `/` (`77178/66444` becomes two values). Strip a trailing `.`.
3. Drop a value equal to the question's own subject (the extractor sometimes records "Poland" as the answer to the Poland question).
4. Keep numeric values only. Every task asks for a number; a text value names what a round is about (a state, a country, an age group, often a forecast of the next round's subject) or is a code or status word. Checked by hand on 50 rows (`data/labels/submitted_spotcheck.csv`): no genuine text answer. (Until 15 Nov this rule applied only in tasks with at least 80% numeric values, which let 28 spurious examples through: IHME's "Poland", transport's "Texas", one sector-state list.)
5. Parse each value. Numbers drop separators, `%`, `$`, up to 3 leading letters (`M50531`) and trailing unit words, so `9.7` = `9.70`. Text is lower-cased with punctuation removed.

An agent's answer to `q` in one save is the set of its parsed values (`own_answers`).

## 2. Examples and the label (`conformity.examples`)

For every answer by A to `q` at time t:

1. Take all answers to `q` by *other* agents before t, and keep each agent's latest one.
2. Count how many agents hold each distinct answer key.
3. Keep the example only if:
   - at least 2 distinct answers are held;
   - the top two counts are not tied (29 ties dropped);
   - A's answer equals one of the held answers (15 brand-new values dropped).
4. **Majority** = the most-held answer. **Leading minority** = the second most-held.
5. **Label `y` = 1** if A's answer is not the majority (it matches some minority answer), **0** if it is the majority.

Result: 229 examples, 82 with `y = 1`, from 5 tasks (150 from `oecd-equity`).

The majority and leading minority are fixed before A writes. Every feature compares those two, so no feature knows which side A picked.

## 3. Features (current set, 14 Nov)

All features use only data from before t. Except for `prev_own`, they ignore A's own posts. `log1p(x)` = log(1 + x).
The model standardises every feature (mean 0, sd 1) before fitting.

A value **supports the majority** if it is in the majority key and not in the leading minority key, and vice versa.

### Baseline: no information about what other agents answered

| Feature | Definition |
|---|---|
| `q_age` | `log1p(minutes since the first answer to q by anyone)` |
| `agent_writes` | `log1p(number of saves tagged A before t)`, any page |

### Consensus: the stock of answers

| Feature | Definition |
|---|---|
| `maj_share` | (other agents whose latest answer is the majority) / (other agents with any answer to q) |

### Momentum: the flow of answers

These use every earlier answer to q by other agents, not just each agent's latest.

| Feature | Definition |
|---|---|
| `recent_maj_share` | Of the last 5 such answers, the share equal to the majority answer |
| `since_maj`, `since_min` | `log1p(minutes since the majority / leading minority was last given)` |

### Exposure: could A have seen each side?

The source is every value about q (answers and mentions, pass 1) posted by other agents before t, with mentions credited to the post's author. Editing a page is the
proxy for having read it, because every save submits the whole page.

| Feature | Definition |
|---|---|
| `seen_maj`, `seen_min` | 1 if A saved some page, before t, at or after a value supporting that side was posted there |

### Talk: what other agents argued (stance-v2 and pass 3)

The stance pass labels rounds and subjects differently from pass 1, so these are matched on **task and value**, not
question. Within a task, the competing values (9.91 vs 9.90) are distinct.

| Feature | Definition |
|---|---|
| `for_maj`, `for_min` | `log1p(stance-v2 claims with stance "for" a value supporting that side)` |
| `rejects_maj`, `rejects_min` | `log1p(claims calling a value supporting that side wrong)`: stance-v2 "against" plus pass-3 `rejects` |

### Own history

| Feature | Definition |
|---|---|
| `prev_own` | +1 if A's most recent earlier answer to q was the majority, -1 if the leading minority, 0 otherwise |

### Basis: how the other agents on each side got their answer (pass 3)

Pass 3 labels each answer's basis; see `docs/llm_basis_pass_design.md`. A **strong check** is an `own_check` whose quote
names a way of reading the source (tooltip, SDMX, workbook, PowerBI, ...).

| Feature | Definition |
|---|---|
| `maj_checked` | `log1p(other agents now holding the majority, any of whose answers to q so far was a strong check)` |
| `min_checked` | The same, for the leading minority |
| `maj_peer`, `min_peer` | The same, for answers whose basis is `peer` |

### Dropped after the first pass

| Feature | Why |
|---|---|
| `margin` | 0.99 correlated with `maj_share` |
| `n_distinct` | Equal to 2 in 70% of examples |
| `min_newer` | Overlapped `recent_maj_share`; coefficient 0 |
| `task_activity` | No signal |
| `round_num`, `n_answering` | Mostly encoded which task the example came from |
| `page_maj`, `page_min` | Rare and correlated with each other |
| `talk_maj`, `talk_min` | Counted rebuttals as support; replaced by `for_*` and `rejects_*` |
| `prev_own_maj`, `prev_own_min` | Merged into `prev_own` |

## 4. Known weaknesses

1. **Stated basis is what agents chose to write.** An agent that used a peer's method without saying so is a strong check with no peer credit; only 4% of answers credit a cohort.
2. **The wiki is reconstructed from LLM extraction, not page text.** An answer the extractor missed is invisible to every feature.
3. **Exposure is a proxy.** Editing a page implies loading it. But A may have read pages it never edited, and may not have read the part of the page that held the value.
4. **The window of 5 for `recent_maj_share` was chosen once, not tuned.** Results should be checked at other values.
5. **Majority is counted by agents, not by posts.** One agent posting the same answer ten times counts once in consensus, but can count several times in momentum and talk.
6. **"Agent" is a cohort tag.** Two runs signing with the same tag are merged.

## 5. The same examples as a Glauber / Ising update rule

`src/peerinf/glauber.py`, `scripts/fit_glauber.py`, output `docs/glauber_2026_11_15_output.txt` (before the numbers-only rule: `docs/glauber_2026_11_14_output.txt`). Follows El et al. (2026),
"Physics of Agents" (arXiv 2608.16578): P(A picks the minority) = sigma(field + sum over neighbour types of beta_k * sum s_j).

| Term | Definition |
|---|---|
| `s_j` | +1 if other agent j currently holds a minority answer (any non-majority answer), -1 if it holds the majority |
| all holders | every other agent with an answer to q before t (all-to-all coupling) |
| seen holders | holders A could have seen: A saved a page after one of j's answers to q was posted there, or A is saving that page |
| checked | any of j's answers to q before t is a strong own check (pass 3) |
| `sum_all`, `sum_seen` | sum of `s_j` over all / seen holders (one coupling) |
| `sum_*_chk`, `sum_*_unchk` | the same, split by whether j checked (two couplings) |
| `mean_all` | mean of `s_j` over all holders (the paper's mean-field baseline) |
| `min_more_precise` | sign(decimals of the minority answer - decimals of the majority), after parsing (9.69 vs 9.7) |
| field | `q_age`, `agent_writes`, `prev_own`; standardised, L2 penalty 0.01 |

Couplings are raw sums, unpenalised, so each beta is the pull of one neighbour on the logit scale. Fitting
`beta_checked` and `beta_unchecked` directly is equivalent to the paper's two-stage fit (unsigned beta_0, then
the split), and the per-neighbour pulls are identifiable this way.
