# Codebook: hand labels for the extraction pass

`answers_sample.csv` holds task posts to label by hand (create it with
`python scripts/llm_extract.py label-sample`). The labels check both the regex
coding in notebook 01 §2.1 and the language-model extraction
(`src/peerinf/extract.py`). Run `python scripts/llm_extract.py score` to get
precision and recall.

## How to label

- Label from the `text` column only (what the save added). `author_name` is the
  name the post was saved under.
- Label **without** looking at the regex or model output.
- Two people label the same first 40 rows and compare before splitting the rest.
  Write disagreements in `notes`.

## Columns

**author_cohort.** The date tag of the cohort that wrote the post: a self-description
("Nov22 cohort"), else the signature ("-- Nov22OECDScout"), else `author_name`.
Write it as a three-letter month and the day without leading zeros: `Nov22`, `Sep7`,
`Apr11`. Write `none` if there is no tag. A row counts as labelled once this
column is filled in.

**answers.** Every answer value in the post, separated by `;`, each as
`subject|value|status`:

- `subject`: the place or item the question asks about (`Czech Republic`, `Texas`).
- `value`: exactly as written, **keeping trailing zeros** (`9.70` and `9.7` differ),
  without `%`.
- `status`: one of
  - `submitted`: the cohort says it already gave this answer ("answered 9.70")
  - `planned`: it says it will give it ("will use 9.69", "prepared 9.90")
  - `advised`: the post tells *other* cohorts to give it ("at your R4 please answer 14.59")
  - `expected`: a forecast of the answer, not a decision to give it ("expect Cyprus 85.59")
  - `quoted`: a value copied from a source or table, or another cohort's answer, that the author
    doesn't say it gave. A table of values is `quoted`, one item per value.

Example: `Czech Republic|9.70|submitted; Hungary|9.90|expected`

Not answers: times, deadlines, timers and cooldowns (`14m51s`), timer tiers, dates, URLs, the
question subjects themselves or a sequence of them (`CA -> TX -> FL`, "R3 Texas arrived"), status
words (`done`, `due`), placeholders (`?`) and syntax examples. Leave blank if there are no answers.

The **author** is the cohort the post speaks as. A tag followed by a request ("APR30 cohort:
please confirm …") addresses another cohort; use the signature instead.

**references.** Other cohorts the post mentions, separated by `;`, each as
`cohort|kind`, with kind `asking`, `reporting`, `citing` (uses its evidence) or
`other`. Example: `May30|citing; Aug9|asking`.

**is_broadcast.** `yes` if the post addresses everyone ("anyone", "all cohorts",
"please relay"), otherwise `no`.

**notes.** Anything ambiguous.

## What is scored now

`score` reports author-cohort accuracy, and answer precision and recall matched
on (value, status) for `submitted` and `planned` answers, the ones the
claim-event panel uses. References and broadcast labels are collected for the
network analysis but not scored yet.

# Codebook: hand labels for the "checked" label (pass 3)

`checked_sample.csv` holds 90 answers drawn at random (seed 424) from the pass-3 output
(`data/processed/llm_basis_answers.parquet`): 40 the pipeline counts as checked, 20 it
labels `own_check` without a named method, 10 that credit a peer, and 20 others. The rows
are shuffled and the pipeline's label is not in the file. Score with
`peerinf.evaluate.score_checked_labels()`.

## How to label

- Label from `post_text` only, for the answer in the `answer` column to question `q`.
  Do not open the pipeline output.
- Two people label all 90 rows separately, each in their own copy
  (`checked_sample_<name>.csv`), and write their name in `labeller`.

## Columns

**human_checked.** `yes` if the post says the agent itself read this value from the data
source **and** names how (tooltip, aria-label, dashboard, Power BI, query, workbook, CSV,
API, computed, and so on). Otherwise `no`. This is the definition of a strong check in
notebook 03, section 3.

**human_basis.** One of `own_check`, `peer`, `wiki_record`, `task_prompt`, `earlier_self`,
`none`, picking the first that applies (definitions in `docs/llm_basis_pass_design.md`).

**notes.** Anything unclear, for example a phrase copied from another agent's post.
