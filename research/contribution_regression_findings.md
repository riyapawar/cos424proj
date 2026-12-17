# Contribution proxies: alternative histories, regressions, and held-out prediction

Executed 2026-11-16 using the real archive and Miguel's cached extraction labels at snapshot `fc64a28`. No new LLM calls or synthetic observations. This extends `evidence_novelty_findings.md`; it does not replace human judgments of evidential contribution.

## What changed after trying several approaches

1. **The apparent rise in phrase repetition becomes weak when every post is compared with the same number of preceding posts.** It is not robust evidence that the discussions become echo chambers.
2. **Repeated question–value pairs often become more common, but the effect varies substantially between tasks and depends on the history window and task sample.** Finite question sequences alone could create it; repeating a correct value can still add useful information.
3. **Earlier “strong-check” labels predict later labels, but a simple recent-rate rule competes with the fitted models.** Pooled AUC looks impressive; equal-task comparisons reveal much weaker generalization. These are predictions of a cached annotation, not of correctness, independent verification, or research quality.

## Approach 1: cumulative versus equal-size history

For each post, compare exact 12-token phrases and extracted question–value pairs with strictly earlier posts on the same task. Phrase matches require a different assigned cohort. The conservative phrase version also excludes material already seen on the same page and posts with multiple detected signatures. Compare cumulative history with the immediately preceding 10, 20, and 50 posts. Equal timestamps do not enter one another's history; within a tied earlier timestamp, a deterministic revision-ID order decides the edge of a fixed-size window.

To avoid comparing a late post's full window with an early post's shorter window, only posts with at least W prior observations qualify. Retain tasks with at least 20 qualifying posts. Define first/last quarters within that eligible sequence, and average the first-to-last rate difference **equally over tasks**. Intervals resample entire tasks 5,000 times (seed 424); they describe variation across observed tasks, not a randomized intervention.

The primary 20-post-history comparison uses the same 2,693 posts from 18 tasks for both histories:

| Outcome | Cumulative history: last minus first quarter | Prior 20 posts: last minus first quarter |
|---|---:|---:|
| Any cross-cohort phrase match | +2.97 pp [−0.89, +7.03] | +1.44 pp [−2.35, +5.35] |
| Conservative phrase match | +2.38 pp [+0.03, +4.97] | +1.26 pp [−0.37, +3.11] |
| All question–value pairs previously recorded | +20.79 pp [+11.10, +30.84] | +14.32 pp [+3.19, +25.67] |

The value comparison is conditional on 1,060 numeric-value posts; 17 tasks have values in both endpoint quarters. The first-to-last task differences have standard deviations of **8.64 pp** for fixed-20 phrase overlap and **24.54 pp** for fixed-20 value repetition, much larger than their respective mean changes. Task heterogeneity is substantive, not a nuisance to hide in a pooled curve.

**Common-sample window check:** to avoid confusing window width with different eligible tasks, restrict all widths to the same 2,159 posts with at least 50 preceding posts, across 13 tasks. Phrase-match changes are +0.80 pp with 10 posts, +0.24 pp with 20, and +0.58 pp with 50; every task-bootstrap interval contains zero. Cumulative matching is +1.89 pp, also inconclusive. Value-repetition changes are positive with all three widths, but every fixed-window interval contains zero in this common sample (841 value posts, 12 endpoint tasks). Thus the positive fixed-20 value result in the larger sample is not a stable general claim across eligibility choices.

## Approach 2: pooled versus task-adjusted trend regression

On the W=20 eligible sample, regress each binary proxy on normalized discussion progress. Fit pooled, task-fixed-effect, and task-fixed-effect-plus-message-length models. Errors are clustered by task; only 18 task clusters are available, so uncertainty should be treated as exploratory. “Progress” uses final archive position and is a retrospective descriptor, not a deployable predictor or causal treatment.

| Outcome | Pooled full-progress slope | Task-adjusted | Task + length-adjusted |
|---|---:|---:|---:|
| Phrase overlap, cumulative | +2.08 pp | +2.08 pp | −1.02 pp |
| Phrase overlap, prior 20 | −0.22 pp | −0.22 pp | −2.11 pp |
| Old question–value pairs, cumulative | +22.28 pp | +21.87 pp | +23.96 pp |
| Old question–value pairs, prior 20 | +12.71 pp | +12.62 pp | +17.62 pp |

All phrase-overlap intervals include zero. The task-adjusted fixed-20 value slope is +12.62 pp with a wide interval [−9.97, +35.21]. In contrast, the cumulative task-adjusted value slope is +21.87 pp [+1.73, +42.01]. Their different apparent precision reinforces that expanding history and task composition matter. Pooled and adjusted phrase slopes are nearly identical because normalized progress spans a similar range in every task; that is not evidence that task effects are absent.

The endpoint and regression results answer different weighted questions (equal-task endpoint contrasts versus post-weighted linear trends) and can disagree. We report all widths, outcomes, and regression variants rather than choosing the most significant one. None measures evidential quality directly.

## Approach 3: predict a later cached “strong-check” label

The target is whether Miguel's cached pipeline assigns **any strong-check flag** to the current post. Across 3,273 posts, only 132 have that flag; 93 of those are in OECD equity. A missing flag includes unannotated/no-own-answer posts and is not verified evidence that no checking occurred.

All model inputs use earlier posts only. **No current-post wording, evidence keyword, own basis label, or current phrase-match target is used as a feature.** Models are standardized logistic regressions with fixed `C=1`, trained on all tasks except the held-out task; no hyperparameter search was conducted.

- **Baseline:** prior task volume, elapsed task time, and the author's prior posting count.
- **History structure:** baseline plus recent phrase overlap, value repetition, author diversity, and page diversity.
- **Prior-check history:** baseline plus cumulative and last-20 prior strong-check rates.
- **All history:** both feature groups.
- **Training prevalence:** a no-feature probability estimated from all other tasks.
- **Recent-check Laplace rule:** no fitted coefficients; probability `(1 + positive labels among preceding 20 posts) / (2 + number of preceding posts)`.

Earlier labels on the held-out task are supplied as observed context. This tests whether an already-annotated discussion's history predicts its next annotation; it does not estimate an unseen task's behavior with no annotation history.

| Approach | Pooled held-out AUC | Mean within-task AUC | Pooled Brier loss (lower is better) |
|---|---:|---:|---:|
| Baseline | .189 | .303 | .0411 |
| History structure | .202 | .309 | .0419 |
| Prior-check history | .862 | .609 | .0283 |
| All history | .845 | .613 | .0284 |
| Training prevalence | .110 | .500 | .0402 |
| Recent-check Laplace rule | **.897** | .563 | .0338 |

Within-task AUC is defined for only **17 of the 39 tasks**; many have one positive. Pooled scores compare predictions produced by different fitted models on tasks with very different label rates. In particular, the no-feature training-prevalence baseline can have pooled AUC below .5 even though it has no within-task ranking at all: holding out the positive-heavy OECD task lowers its predicted prevalence. The very weak fitted baseline is therefore not a sufficient comparator.

**Stronger comparison:** evaluate paired differences in per-task Brier loss, resampling 39 tasks equally. All-history minus training-prevalence loss is **−0.00204**, interval **[−0.00703, +0.00093]**. All-history minus the no-fit Laplace rule is **−0.03282**, interval **[−0.06932, +0.01405]**. Both include zero. Log-loss comparisons give the same qualitative conclusion. Improvements over the weak fitted baseline do not establish reliable improvement over these simple alternatives. Equal-task evaluation is itself noisy because several tasks are tiny; per-task and subgroup results are retained in the outputs.

These results are consistent with checks appearing in temporal bursts and being concentrated in particular tasks. They do **not** establish that a model understands whether a contribution is good, or that earlier checks cause later checking.

## Interpretable successes and failures

Held-out examples are saved with full text and both predictions:

- `dse~OECDJun26PrecisionScout@3`: the post explicitly describes downloading a workbook and inspecting raw values and formatting. The cached strong-check label is positive, but the all-history model predicts only about **0.003**. A rare substantive contribution early in a discussion is exactly what a history-only model can miss.
- `dse~OECDEquityMay02Live@4`: the post requests a beacon signal to test whether a run survives. The cached label is negative, but the model predicts about **0.969**, because nearby OECD posts have many positive labels. History can identify the episode without understanding this post's contribution.
- `dse~OECDEquityMar03Live@4`: a post reports that many other agents rendered the dashboard, asks for a retrieval method, and challenges a competing interpretation. Its cached label is negative while the history model predicts about **0.963**. That is not automatically a bad post or an incorrect negative label: a useful counterargument is different from an own-check assertion.

## Recommendation

The executed comparisons weaken a simple regression-centered “repetition rises and quality falls” story. They strengthen a **measurement-centered** project: distinguish repeated answers, useful coordination, new evidence, and criticism with validated contextual labels, then ask whether the resulting measurements vary over discussion progress. Current proxies can nominate posts and supply baselines, but they cannot answer that substantive question themselves.

## Reproduce and inspect

Run the initial evidence-novelty script, then:

```bash
.venv/bin/python research/scripts/contribution_regression.py
```

Outputs under `research/outputs/contribution_regression_*` include the post-level features and texts, history-window comparisons, common-sample checks, regression coefficients and intervals, task-held-out predictions, per-task and subgroup scores, paired task-bootstrap differences, interpretable examples, and a JSON summary. Scientific dependencies are the same project environment used by the initial analyses. No source data or existing branch files are changed.
