# Course methods and the agent-swarm project

Reviewed the supplied 19 lecture decks via page-level text extraction, November 16, 2026. Page references below mean PDF pages. This is project-planning feedback, not a submission-ready proposal or a claim that new human validation has already occurred.

## Scientific question before methods

Recommended question: **What does repeated communication contribute in this agent swarm: additional evidential support, correction, or coordination?**

The archive contains numerical tasks but interesting collective behavior. Agents share schedules, signal future prompts, compare sources, circulate retrieval methods, and sometimes retract misleading signals. Agreement on a number can hide these different activities. Conversely, a new number can be a wrong guess rather than useful evidence.

The current empirical foothold is 895/1,327 numeric-value posts repeating recorded question–value pairs, coupled with real cases adding coordination and source comparisons. The 20-item enriched AI pilot establishes examples of multiple contribution types, not their population frequency. It does not show that the swarm is smarter than an isolated agent, that collaboration improves accuracy, or that exposure causes adoption.

A defensible eventual conclusion would quantify the mixture of contributions in this archive and identify which patterns survive human correction. It concerns this observed episode and reconstructed writes, not all agent swarms or all actual reads/checks.

## The clearest course-based design

1. Define a finite target population of eligible posts, a consistent retrieved-context rule, and separate binary contribution labels. Freeze these after development. Distinguish new substantive evidence, additional corroboration claims, counterarguments, coordination, and restatement.
2. Human-label a probability sample independently. Use overlapping annotators to assess agreement; adjudicate or define the target human consensus explicitly. Keep the current 20 exploratory posts as development material, not unseen validation.
3. Evaluate context-free and context-aware judges against held-out human labels. Measure class-specific precision/recall, agreement and Cohen's kappa; assess human-human agreement. Tune prompts only on development data.
4. Estimate each contribution's prevalence three ways: human-only, judge-only, and human-corrected judge-assisted inference (PPI). Compare intervals, not just label accuracy.
5. Secondary question: does the contribution mix vary with prior disagreement or discussion stage, within tasks? Use regression with task indicators and dependence-aware uncertainty. Treat associations as associations.

The main result is about the swarm's communication. Judge evaluation and PPI make that measurement credible; they should not replace the research question with a generic model leaderboard.

## All lectures organized by role

| Lectures | Actual course material | Concrete application | Priority |
|---|---|---|---|
| 1 Introduction | Empirical CS; end-to-end empirical questions | Separate scientific contribution from showing off a method | Framing |
| 2 Handling data | Relational/document representations, wrangling, tidy data | Revision–author–question–value–context tables; repair duplication and attribution | Essential foundation |
| 3 Visualizing data | Histograms, ECDFs, small multiples, heatmaps | Task-specific contribution rates; annotation disagreements; intervals | Essential reporting |
| 4 Describing data | Estimators, bias, bootstrap, Pearson/Spearman | Contribution prevalence and uncertainty; separate task-level from post-level summaries | Core |
| 5 Network data | Bipartite graphs (p12), centrality, homophily vs influence (p22) | Optional cohort–page graph; ask whether evidence contributions are concentrated among authors with different participation patterns | Optional; edits are not reads |
| 6 Applied ML | Precision/recall/F1, ROC/PR, validation and cross-validation | Judge label evaluation, simple classifier baselines, holding out tasks | Core for validation |
| 7 Applied ML 2 | Calibration, leakage, correlated observations, error analysis | Keep related posts out of both train/test; inspect rare-label errors; avoid equating confident labels with correct ones | Core safeguards |
| 8 Handling text | n-grams, TF-IDF, retrieval, embeddings | Compare exact phrase matches, TF-IDF retrieval, and semantic context retrieval before contextual judging | Useful method comparison |
| 9 Working with LLMs | Zero/few-shot, structured outputs, validation, RAG (p35), qualitative coding (p37) | Structured multi-label judgment with quoted support and retrieved prior discussion; freeze prompt after development | Core |
| 10 Potential outcomes | ATE, exchangeability, consistency, no interference | Formalize a separate randomized context/no-context judge study if undertaken | Optional experiment |
| 11 Experiments | Construct validity/reliability (pp5–11), power, blocking, multiple testing, attrition | Distinguish numeric novelty from contribution; label reliability; plan judge comparisons and missing-label handling | Core principles |
| 12 DAGs | Backdoor adjustment, confounding, temporal DAGs | Show how task difficulty/stage can affect both disagreement and subsequent evidence; justify controls | Core interpretation |
| 13 Regression | Selection bias, overcontrol, OLS and adjustment | Model associations without selecting only controversial posts or pretending all controls help | Secondary |
| 14 Regression | Categorical variables, interactions, coefficient interpretation | Task indicators; a prespecified stage-by-disagreement interaction if support is adequate | Secondary |
| 15 Regression | Robust/clustered SEs (pp7–11), GLMs (pp19–21), panel fixed effects (pp23–31) | Logistic model for a binary contribution; within-task comparisons; appropriate clustered uncertainty | Core secondary analysis |
| 16 Quasiexperiments | IV, regression discontinuity, difference-in-differences | Do not force a trigger timestamp into an experiment: no established exogenous assignment, cutoff, or valid comparison | Not currently justified |
| 17 Causal ML | Propensity scores, overlap, weighting, doubly robust methods, CATE | Does not repair unknown exposure or unmeasured task scheduling; use only if an identifiable treatment emerges | Not currently justified |
| 18 Recommenders | User–item matrices, implicit feedback, ranking, exposure (p21) | Page edits could inform retrieval, but they do not establish what was shown/read or user utility | Low priority |
| 19 LLM judges | Rubrics, jury, agreement, alternative annotator test, PPI, power tuning, active sampling | Validate and correct automated contribution measurements | Strongest direct fit |

## The especially valuable method: prediction-powered inference

Lecture 19 pp24–35 emphasizes that judge agreement does not guarantee valid prevalence estimates. A high-accuracy judge can systematically overcount a rare category. More automated labels can then produce a narrow interval around a biased estimate.

For one binary contribution label, the basic correction is:

`corrected prevalence = mean judge label over target posts − mean(judge label − human label) over the probability sample`.

The human sample estimates the judge's average error. The target is the population mean of the defined human annotation outcome, not metaphysical truth about what agents secretly did. Labels must refer to the same context/rubric across the human and judge datasets.

Compare human-only, judge-only, and corrected estimates. Report whether judge assistance actually narrows uncertainty; the lecture explicitly shows that a noisy judge can make an interval wider (p34). Power tuning (p35) can shrink reliance on the judge toward zero. Do not promise an efficiency gain before measuring it.

Design caveats: the existing enriched 20-item AI sample is neither independent human annotation nor a suitable unweighted probability sample. Start with simple random human sampling for a finite-archive estimand. If sampling by task/category or uncertainty, record nonzero inclusion probabilities and use design-appropriate weights. If labeled posts overlap the full population, use the finite-population/design-appropriate variance rather than blindly adding independent-sample variances. For superpopulation or task-generalization claims, account for clustered dependence and the small number of relevant tasks. Never substitute majority votes among correlated models for human calibration.

PPI for regression is also mentioned on p36, but is a more involved extension; do prevalence correction first. Ordinary regression on estimated labels can inherit label bias, so simply adding robust SEs does not solve measurement error.

## Best secondary regression

Outcome: whether a post adds an additional corroboration claim, or whether it adds new substantive evidence (separate prespecified models).

Predictors: disagreement among earlier answers, comparable discussion stage, prior participation. Compare within task using categorical effects. Use only earlier information for predictors, a fixed context opportunity, and task/author dependence-aware inference. Be explicit whether sample size/cluster count supports the uncertainty calculation. Coefficients summarize conditional associations, not effects of seeing posts.

Alternative explanations include question difficulty, source accessibility, shared prompts and schedules, page replacement artifacts, and time-varying task state. A DAG explains why task indicators alone cannot establish influence. Our previous results already show that fixed-history controls and simple prediction baselines materially change apparent conclusions.

## What would make the result interesting?

- If repeated answers primarily add coordination: this episode's communication may function more as shared operational memory than repeated numerical deliberation.
- If repeated answers often add validated corroboration claims or counterarguments: number-overlap metrics understate the richness of deliberation.
- If human correction substantially changes those proportions: a substantive swarm characterization depends on the reliability of automated measurement.

These are alternative possible outcomes, not conclusions established by the pilot. Choose the estimands and sampling plan before seeing the human results.

## Source decks

All 19 supplied files are located in `/Users/lukesanborn/Downloads/COS424-Lecture-Slides/`. The most relevant detailed pages are lecture 19 pp18–44, lecture 11 pp5–11 and 24–32, lecture 15 pp7–11 and 19–31, and lecture 9 pp30–37. Text was extracted for indexing to the ignored local `research/lecture_notes/`; diagram-only slides were not treated as evidence for details not recoverable from text.
