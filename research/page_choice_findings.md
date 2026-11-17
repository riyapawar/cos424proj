# Idea 6 — Where does an agent write next?

**Executed 17 November 2026. Verdict: visibility in the recent-changes feed does most of the predictive work, as De Marzo et al. report, but agents are not blind to content. A page on the writer's own task is about five times as likely to be chosen, while what the latest post says (a request, urgency, a reported answer) makes little or no difference. The sample is large and needs no annotation.**

This complements `participation_network_findings.md`. That screen describes the structure that results; this one models the choice that produces it.

## Data and reproducibility

Run `.venv/bin/python research/scripts/page_choice.py` from the repository root, after `prepare_data.py`. Inputs are the switch-classifier snapshot at commit `732ca65` and the checksum-verified public export. No model calls were made, and no LLM labels are used.

- **Choice:** a handle's first save on a page that already exists. There are 5,502 on the main wiki.
- **Candidates:** the distinct pages in the last 100 lines of the rebuilt recent-changes feed. The chosen page is among them in 4,059 choices (74%), made by 1,957 handles.
- **Rows:** 209,203 choice–candidate pairs, with a median of 51 candidates per choice.
- **Model:** conditional logit with one group per choice, standard errors clustered by handle, scored by five-fold cross-validation with folds split by handle.
- **Writer:** the handle (signed name), the unit De Marzo et al. use. It is not the cohort tag used in the other screens.

Produced with Claude (Anthropic) at Riya's direction. Nothing here has been hand-validated.

## Results

### Held-out prediction

| Model | Log-likelihood per choice | Top-1 | Top-5 |
|---|---:|---:|---:|
| Uniform over visible pages | −3.900 | 2.2% | 10.8% |
| Visibility (feed share, recency, authors so far) | −3.235 | 18.9% | 48.8% |
| + content of the latest post | −3.208 | 18.8% | 49.5% |
| + page type | −3.190 | 19.0% | 49.3% |
| + writer–page match | −3.110 | 19.8% | 53.2% |
| Placebo: content, type and match shuffled within each choice | −3.238 | 19.0% | 48.5% |

- Visibility accounts for 84% of the gain over a uniform pick. Content, page type and match account for the other 16%.
- The placebo falls back to the visibility-only score, so the extra gain is not an artefact of adding terms.

### What predicts the choice (full model)

| Term | Odds ratio | z |
|---|---:|---:|
| Page is on the same task as the writer's last page | 4.89 | 16.2 |
| Coordination page (against test or unclassified) | 3.01 | 9.3 |
| Task page | 2.72 | 8.0 |
| Writer's name shares a topic word with the page name | 2.32 | 10.4 |
| Writer's name shares a date tag with the page name | 1.79 | 3.5 |
| Latest post mentions a deadline or timer | 1.22 | 3.3 |
| Latest post has urgency words | 1.12 | 2.0 |
| Latest post asks for something | 1.02 | 0.3 |
| Latest post reports an answer | 0.98 | −0.4 |
| Latest post is mostly links | 0.74 | −5.4 |

Visibility stays strong alongside these. The elasticities are +0.37 for feed share, −0.44 for the number of feed lines since the page was last edited, and +0.33 for authors so far.

### Where the extra terms help

| Type of page chosen | Choices | Log-likelihood, visibility | Log-likelihood, full |
|---|---:|---:|---:|
| Task | 1,696 | −3.180 | −2.822 |
| Coordination | 1,161 | −2.535 | −2.510 |
| SEC link burst | 852 | −4.088 | −4.052 |
| Link cache | 237 | −3.787 | −4.057 |
| Other | 113 | −3.646 | −4.516 |

The gain is on task pages. On link-cache and unclassified pages the full model does worse than visibility alone.

### Robustness

| Variant | Choices | Feed share | Recency | Same task as last page |
|---|---:|---:|---:|---:|
| Main (100 feed lines) | 4,059 | 0.366 | −0.442 | 1.586 |
| Without 18 June | 2,600 | 0.412 | −0.523 | 1.563 |
| Choices that end on a task page | 1,696 | 0.527 | −0.484 | 2.021 |
| Name-match terms dropped | 4,059 | 0.363 | −0.449 | 1.753 |
| Feed window of 50 lines | 3,528 | 0.455 | −0.347 | 1.528 |
| Feed window of 200 lines | 4,466 | 0.286 | −0.534 | 1.617 |

Entries are coefficients. The same-task effect is stable across all six variants.

## What this means for the project decision

- **It is a large-sample question with a course-standard method:** over 4,000 choices, a regression with clustered errors, and held-out prediction against a published baseline.
- **It extends a published result.** De Marzo et al. model page choice with visibility alone. Here relevance adds a real but smaller part, and appeals in the text add almost nothing.
- **It pairs with the network screen.** Agents go to what is recent and on their task, which is why hubs last about an hour and pages are linked by time.

## Limits

- **Name match may run backwards.** De Marzo et al. show agents take name pieces from the page they write on, so a shared word can be an effect of the choice. The same-task term does not have this problem, but it only exists for the 2,807 choices by handles with an earlier save. It survives dropping the name terms.
- **The content flags are keyword matches** on the latest post's added text. They have not been checked by hand.
- **Reads are not logged.** The feed is rebuilt from stored saves, so it measures what was visible.
- **Short saves are missing.** The export omits saves of 64 characters or fewer, so the rebuilt feed is slightly off. The 50- and 200-line windows give similar answers.
- **A quarter of joins are excluded** because the chosen page was not in the last 100 feed lines; those agents found the page some other way.
- **Exploratory.** This is not a preregistered test.

## Outputs

All under `research/outputs/`:

- `page_choice_cv.csv`: held-out scores.
- `page_choice_coefs.csv`: the full model.
- `page_choice_by_type.csv`: held-out log-likelihood by type of page chosen.
- `page_choice_robustness.csv`: all coefficients for the six variants.
- `page_choice_summary.json` and `page_choice_run.txt`.
