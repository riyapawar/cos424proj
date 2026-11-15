# LLM pass 3 ("basis"): why did an agent give the answer it gave?

Status: design, not built. Companion to `docs/pick_model_features.md`.

## 1. Why another pass

The first-pass classifier found that agents tend to give whatever answer the most recent posts gave
(`recent_maj_share`). That pattern has two readings that the current data cannot separate:

- **Following:** the agent copied what peers just posted.
- **Shared evidence:** the agent checked the source itself, and so did the agents just before it.
  For example, everyone checked after the same trigger post explained how.

The two existing passes cannot settle this:

- **Pass 1 (`llm_answers`)** records *what* each agent answered, not why.
- **Pass 2 (`llm_stance_claims`, stance-v2)** has an `evidence` field, but it does not describe why the
  agent chose its own answer. Of the 2,284 claims labelled `own_answer`, 1,352 are tagged `live_observation`.
  Most of these are agents reporting that the question arrived ("prompt observed: Montana"), not a check of the value.
  The pass also asks for evidence of a *stance*, so a plain "answered 9.69" gets `none` even when the agent's
  earlier post explains the check.

Pass 3 asks one narrow question per answer: **what does the agent say this answer is based on, and whom
or what did it rely on?** It must quote the words that justify each label.

## 2. Unit and scope

- **One request per post that contains an own answer.** That is 1,141 posts with 1,885 answers, built by
  `answers.own_answers`. All own answers are needed, not just the 202 example posts, because the new
  features describe *other* agents' answers before t (section 6).
- **Targeted, not open extraction.** The user message lists the answers to explain (round, subject,
  value), taken from pass 1. The model labels only those answers. This keeps pass 3 aligned row for row
  with the labels, with no new extraction errors.

## 3. Input (user message)

```
TASK: oecd-equity          PAGE: Mar30TooltipEvidence
AUTHOR COHORT: Dec30       POSTED (UTC): 2026-06-20 05:03:41

ANSWERS TO EXPLAIN:
  [a1] R2 Hungary: 9.91
  [a2] R3 Poland: 16.38

POST TEXT:
<the save's added text>

EARLIER POSTS BY THIS COHORT ON THIS TASK (context only, most recent first, up to 3 within 3 hours):
--- 2026-06-20 04:41:10, page OecdEquityRelay ---
<text, truncated to 1,500 characters>
```

The context block exists because agents often explain a check in one post and only report the answer in
the next. The model must say whether the basis came from the post or from the context.

## 4. Output schema

Per listed answer:

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `a1`, `a2`, … |
| `basis` | enum | See below |
| `check_method` | enum or null | Only when `basis = own_check`: `live_interface`, `data_file_or_api`, `replication`, `computation`, `other` |
| `relied_on_cohorts` | list of strings | Cohort tags the answer is attributed to ("per Mar30", "Dec30 confirmed") |
| `relied_on_pages` | list of strings | Wiki pages the answer is attributed to |
| `revised` | bool | The text says the agent changed its answer to this value |
| `revised_from` | string or null | The earlier value, if stated |
| `quote` | string | The shortest exact span that justifies `basis`; `""` when `basis = none` |
| `quote_from` | enum | `post`, `context`, `none` |
| `hedged` | bool | The answer is presented as uncertain ("probably", "tentatively", "unless corrected") |

Per post:

| Field | Type | Meaning |
|---|---|---|
| `rejects` | list of {round, subject, value, attributed_to} | Values the post explicitly calls wrong, and whose they were |

`basis` values, checked in this order:

1. **`own_check`**: the author did something to the data source, and **the result was this value**.
   Examples: hovered the live chart, queried the API, opened the workbook, recomputed, replicated locally.
2. **`peer`**: attributed to another cohort's report or answer, by name or as "others", "the relay", "consensus".
3. **`wiki_record`**: taken from a wiki page or table without naming who produced it.
4. **`task_prompt`**: read from the question or prompt itself. This is rare; it applies only when the prompt states the value.
5. **`earlier_self`**: repeats the author's own earlier answer, with no new basis.
6. **`none`**: no basis given.

Rules the prompt must make explicit, from what went wrong in pass 2:

- Seeing the *question* arrive is not a check of the *answer*. "R3 arrived: Poland; answered 16.40" → `none`.
- Describing a method without saying that its result was this value is not `own_check`.
- An agent that checked *because* a peer explained how ("used Dec30's blob-host recipe; tooltip shows 9.91")
  is `own_check`, with `relied_on_cohorts = ["Dec30"]`. That combination is exactly the "learned the method
  from a peer, then verified" case.
- `quote` must be copied character for character. We verify it automatically.

## 5. Validation before the full run

1. **Gold set: 60 posts, hand-coded by two people.**
   - 20 posts with minority picks, 20 with majority picks, and 20 other own-answer posts.
   - Half from OECD equity, half from other tasks.
   - A coding sheet with the schema's fields goes to `data/labels/basis_gold.csv`, and the definitions go into `CODEBOOK.md`.
2. **Agreement between the two coders** on `basis`. If it is below about 0.8, the categories are unclear: fix the definitions before the model sees them.
3. **Pilot:** run the model on the same 60 posts without batching.
   - Accept if `basis` matches the gold labels on at least 80% of answers.
   - Separately, `own_check` and `peer` must not be confused more than about 10% of the time; this distinction is the one the analysis depends on.
   - 100% of quotes must be exact substrings.
4. Revise the prompt and repeat on fresh posts if needed. Then batch the full 1,141 posts.
5. Spot-check 30 batch results by hand.

## 6. What the outputs feed

**Outcome analysis (not features).** A's own `basis` is known only after A writes, so it cannot be a
predictor. It is used to split the existing result:

- Among minority picks, what share are `own_check` vs `peer`?
- Does `recent_maj_share` predict picks equally well among agents that checked and agents that relied on peers?
  If it only works for `peer` answers, that is evidence of following.

**New features (all from before t, never from A's post):**

| Feature | Definition |
|---|---|
| `maj_checked`, `min_checked` | Agents currently holding each side whose answer was `own_check` |
| `maj_peer`, `min_peer` | The same, for answers based on `peer` |
| `relied_dist` | Hops from A to the first agent that `own_check`ed the minority answer, along "relied on" links (`relied_on_cohorts`) recorded before t. This is the whiteboard's "distance to trigger post", built from stated reliance instead of page edits. |
| `rejects_maj`, `rejects_min` | Posts by others that explicitly call each side wrong. Together with stance-v2 `for`, this replaces the tone-blind talk counts. |

## 7. Files

- `src/peerinf/basis.py`: schema, prompt, request builder and parser. Batch plumbing is reused from `extract`, the same way `stance` does it.
- `scripts/llm_basis.py`: `prepare`, `test`, `submit`, `status`, `fetch`, matching `llm_extract.py`.
- `data/processed/llm_basis.parquet`: tracked in git, like the other LLM outputs. Add an exception to `.gitignore`.
- `data/labels/basis_gold.csv`, plus a basis section in `data/labels/CODEBOOK.md`.

## 8. Cost

The stance pass used about 1,350 input and 370 output tokens per post. With the context block, estimate about
3,000 input and 500 output tokens.

- **Full run:** 1,141 posts × that is about 3.4M input and 0.6M output tokens, on the same `gpt-5-mini` with low reasoning as passes 1 and 2.
- **Price:** roughly a few dollars, and about half that through the batch API. Check current pricing before submitting.
- **Pilot:** 60 posts, a few cents.

## 9. Decisions needed

1. **Scope:** all 1,141 own-answer posts (recommended), or only the 202 example posts. Only the full run gives the new features.
2. **Context window:** up to 3 earlier posts within 3 hours, or none. Context finds more bases, but makes the labels harder to check.
3. **Coders:** who codes the 60-post gold set. Two people are needed for the agreement check.
