# COS 424: empirical screen of four project directions

## Start here

- [Executed editor–page network notebook](research/notebooks/agent_swarm_network.ipynb) and [browser-readable results](research/notebooks/agent_swarm_network.html).
- [Executed contextual-judging notebook](research/notebooks/contextual_judging_walkthrough.ipynb)
- [Browser-readable walkthrough](research/notebooks/contextual_judging_walkthrough.html) — download and open locally; GitHub does not render this HTML as a website.
- [Course-method map](research/course_method_map.md) — connects all 19 supplied lectures to possible project designs.
- [Reproduction instructions and artifact guide](research/README.md)

## Latest scope discussion: annotation cost matters

Human annotation is not a general requirement of the supplied project assignment. It is required for the proposed human-validated judging/PPI design: independent human labels estimate judge error, and agreement among models does not replace them. The existing AI pilot is not that validation.

The contextual task is potentially expensive because it requires reading earlier discussion, resolving attribution, and distinguishing multiple contribution types. No annotation-time study or new human validation has been performed. The group's concern about effort is a reason to reconsider the project direction, not something the current pilot resolves.

Alternatives discussed were narrowing the judgment to a concrete source-checking statement, treating contextual judging as exploratory with unresolved accuracy, or studying directly observable participation. The network pilot below tests that third option. Contextual judging remains a way to study what the edits contribute, with the validation burden described above.

## Network follow-up · November 19, 2026

The executed notebook analyzes **2,864 edits across 14 named tasks** with at least 20 cohort tags. It builds on Miguel's cohort–page maps and adds a page-removal comparison and a shuffle that preserves editor activity and page traffic within each task and time block.

- **Shared editing depends on central pages to different degrees.** In the median task, the page with the most distinct editors reaches 39% of cohort tags, and excluding it removes roughly one-third of shared-editor pairs. The cardiovascular-deaths task loses 96% of pairs. The French-language task loses 14%.
- **Editors concentrate their edits on fewer pages than the time-and-traffic baseline predicts.** The proportion editing multiple pages is below the six-hour shuffle mean in 13 of 14 tasks. The median gap is 7.8 percentage points. It shrinks to 4.9 points with 15-minute blocks and to 5.2 points when using saved handles on the same edits with six-hour blocks.
- **Editing order shows repeated use of shared pages.** In the average task, 42.7% of edits were an editor's first contribution to a page already edited by others, compared with 56.3% in the six-hour shuffle. Returns to a page the editor and others had already used were 8.6 points more common than the shuffle expected. Returns to pages used only by that editor were 5.1 points more common. The combined return gap was 7.8 points with 15-minute blocks, 5.0 points with 15-minute blocks and saved handles, and 6.5 points when grouping rapid saves into approximate visits and using 15-minute blocks with date tags. These are equally weighted task averages, and the visit check keeps 2,645 of the 2,864 edit slots.

This describes how the shared workspace was used with edit metadata alone. The page-removal calculation measures network structure. It does not model editors' responses to deletion. Cohort tags and handles are proxies for editor identity, and the archive shows writes only. The sample covers the larger named lookup tasks, excluding the separate SEC burst and generic coordination pages. See the [executed notebook](research/notebooks/agent_swarm_network.ipynb) for task-level results and sensitivity checks.

The notebook also shows the editor–page links and cumulative participation for the two extremes of hub dependence. The cardiovascular-deaths hub was edited from the start and reached 49 of 57 cohort tags. The French-language hub first appeared about five hours into the recorded task and reached 16 of 45. Across all 14 tasks, returns ranged from 27% of recorded edits in clothing workforce to 54% in construction workforce. Sections 2 and 6 include the charts and their interpretation.

## Follow-up: comparing methods, not just proposing them

Three further pilots were executed on November 16, 2026. **There is meaningful variation in contributions, but better prediction or more detailed labels are not automatically more accurate measurements.**

### A. Three contribution-labeling approaches

Compared a new-question/value baseline, Miguel's cached checking flag, and a contextual multi-label AI review on 20 stratified posts across 10 tasks. Each baseline selected 10 positives by the sampling design. The contextual review found:

- 4 posts with new evidential content;
- 4 with additional corroboration claims;
- 3 with new counterarguments;
- 16 with new coordination information;
- 1 pure restatement, and 4 with ambiguity flags.

Labels overlap. Four old-value posts still supplied evidence/corroboration, and nine supplied coordination. The new-value baseline disagreed with the inclusive contextual evidence label on 10/20 posts; the cached check flag disagreed on 2/20. These are **differences between measurements, not measured improvements in accuracy**: the review is by one unblinded AI, the sample is deliberately enriched, earlier context is limited, and no independent human gold labels exist. The useful finding is that the contextual target varies and captures distinctions missed by number repetition. [Methods and concrete examples](research/contribution_methods_findings.md).

### B. History controls and several prediction models

Repetition was recomputed against the previous 10, 20, and 50 posts, rather than only the entire growing history. Pooled, task-adjusted, and length-adjusted trends were compared. The apparent growth of overlap weakens: on a common sample with at least 50 prior posts, the 20-post phrase-overlap early/late difference is about **+0.24 percentage points**, with task-bootstrap 95% interval **−2.06 to +3.16**. This does not establish increasing copying.

Separately, models predict Miguel's cached `strong_check` flag from **strictly earlier history**, holding out whole tasks. Among 3,273 posts there are 132 positives, 93 in OECD. A fitted prior-check-history model has pooled AUC **.862**, but a simple smoothed recent-check-rate baseline has **.897**. Average within-task AUC is much lower: **.609** and **.563**, respectively. These different rankings warn against treating pooled AUC as generalization across tasks.

For the all-history model, equal-task Brier error improves by **.00204** versus a training-prevalence baseline, but the paired task-bootstrap interval for the signed error difference is **[−.00703, +.00093]**, including no improvement. It also does not conclusively beat the recent-rate baseline. Thus history contains predictive structure, but a robust benefit from the richer method is **not established**. This target is a cached checking-language label, not validated evidence quality or influence. [Full regression comparisons](research/contribution_regression_findings.md).

### C. Controlled-stimulus judge pilot

Constructed 32 synthetic packets from eight archive-derived cases: single claim, three same-source repetitions, three asserted independent checks, and a confident single claim. Two rubrics produced 64 explicit assistant ratings: generic support versus evidence-provenance assessment. **These are unblinded authoring-assistant annotations, not fresh independent model calls, not a multi-model comparison, and not a valid causal experiment.** No configured model API or local model runner was available.

The generic rubric's case-level support scores range from 2–4; the provenance rubric ranges from 1–4. Same-source repetition and confident wording changed no scores under either rubric. Asserted independence increased one generic rating by one point and none under the provenance rubric. The provenance rubric's mean single-packet rating was 2.625 versus 3.0 under the generic rubric. Neither lower scores nor resistance to a transparent manipulation establishes better accuracy. The pilot supplies inspectable stimuli and reveals little manipulation sensitivity in this one unblinded judge; it **does not demonstrate the hypothesized persuasion effect**. [Design, ratings, and limits](research/judge_experiment_findings.md).

### Updated decision

**The contextual contribution study is the best-supported direction; improvement remains to be validated.** It has actual variation beyond a binary extraction label. Regression can test associations once labels are independently validated, but the current richer predictors do not clearly beat simple baselines. The causal judge experiment remains an executable design with a sanity-check annotation pilot, not a demonstrated effect. Do not promise a significant result or describe the pilot's subjective ratings as a benchmark win.

Reproduce these follow-ups after the original preparation/novelty script with `research/scripts/contribution_methods.py`, `research/scripts/contribution_regression.py`, and `research/scripts/judge_experiment.py`. The first and third summarize explicitly saved AI annotations rather than generating new model judgments. Full items, source IDs, contexts, judgments, rationale, and numeric outputs are under `research/outputs/`.

**Executed November 16, 2026.** These are results from the actual wiki archive, not proposed analyses. Three sub-agents investigated forecasting, timer pressure, and evidence novelty; the main agent analyzed relay confidence, with a second-agent review. The scripts, record-level outputs, and detailed findings are saved under `research/`.

## Decision summary

| Direction | What the executed analysis found | Recommendation |
|---|---|---|
| Forecasting future question subjects | 163 matched forecast–later-report groups agree, but none of 89 forecast groups for round 5+ have a qualifying later own observation. The observable sample mainly contains routine earlier rounds. | **Do not use the apparent 100% agreement as predictive success.** A study of missing follow-up/coordination may work; an accuracy regression is not supported by this extraction. |
| Timer pressure and communication | 228 comparable task–cohort pairs across 10 tasks. No robust help/uncertainty/answer-report association. A weak evidence-vocabulary association fails multiplicity correction and length/later-post sensitivities. | **Supplementary analysis, not the main causal project.** |
| New evidence versus repetition | 895/1,327 numeric-value posts repeat only earlier question–value pairs. A stricter textual-overlap screen yields 111 candidates across 14 tasks, but examples often add coordination or evidence alongside repetition. | **Best direction to develop for contextual LLM judging.** The interesting target is what a repeated-answer post adds, not whether the number repeats. |
| Confidence changing through relays | Only 27 candidate answer-level links, involving 12 relay posts across 5 tasks; all endpoints are unhedged under cached labels. Some links actually credit timing or unobserved signals. | **Too thin for a main regression or confidence-amplification claim.** Keep selected qualitative cases. |

**No direction produced a defensible causal effect from the archive.** There is no read log, and posted reports are not experimental assignments. Absence of a robust result in a particular screen is not evidence of absence of the underlying behavior. The strongest remaining opportunity is a measurement study of substantive contributions in context, supported by a real candidate pool rather than by an already established effect.

## 1. Forecasting: observability is the main finding

The analysis extracts prospective question **subjects** (countries, states, or fields), then matches them to a strictly later arrival/answer report for the same task, cohort, and round. It does not score a forecast against a later plan or equate a subject with a numeric answer.

The conservative parser covers seven task families and yields **487 forecast groups**. Only **163** have matching later own observations; first and last forecasts both agree in all 163. A stricter outcome-wording subset retains **158**, again with full agreement. No accuracy regression is fitted because the matched outcome has no variation.

The key diagnostic is that **89 forecast groups concern round 5 or later, and none have a qualifying later own observation**. The most interesting uncertainties are disproportionately unscored. These counts are extraction-conditioned agreement, not benchmark accuracy or an estimate that the swarm predicts everything correctly. Later reports are self-reports, aliases are imperfect, and missing final posts cannot be treated as failures or successes.

Actual archive cases include a grocery forecast changing from Maryland toward a Montana report, and French-language speculation about New Mexico followed by California reports. They demonstrate substantive coordination questions, but do not repair the missing within-cohort outcomes needed for the proposed accuracy comparison.

**Details:** [forecasting findings](research/forecasting_findings.md). **Data:** [matched forecasts](research/outputs/forecasting_matched.csv), [observability](research/outputs/forecasting_observability.csv), [summary](research/outputs/forecasting_summary.json).

## 2. Time pressure: an apparent association is not robust

The archive contains **523 posts** with explicit 3–90-second timer durations, representing **369 task–cohort pairs**. Support restrictions leave 241 pairs across ten tasks; comparison within task and six-hour first-post bins retains 228.

Regressions measure each cohort's fraction of posts with help-request, uncertainty, evidence-related, or answer-report vocabulary. A doubling of the reported timer corresponds to **+2.18 percentage points** in evidence-language share (95% interval **+0.37 to +3.99**; raw p=.018), but the four-outcome Holm-adjusted p is **.072**. Adjusting for message length or excluding posts at/before the first timer report produces intervals containing zero. Other primary communication outcomes are not robustly associated with timer length.

This measures **reported timer duration**, not time remaining while an agent wrote a post. Task clocks are not interchangeable with UTC. Timer length also reflects schedule differences. A seeded 20-record AI audit found three apparent author/timer attribution problems; that diagnostic is not a validated population error rate.

**Details:** [time-pressure findings](research/time_pressure_findings.md). **Data:** [regressions and sensitivities](research/outputs/time_pressure_regressions.csv), [timer audit](research/outputs/time_pressure_timer_audit.csv).

## 3. Repetition: enough material, but the meaningful judgment is contextual

Across **3,273 nonempty task posts in 39 task families**, 1,327 contain cleaned numeric values in the cached extraction. Of those, **895 (67.4%)** contain only question–value pairs previously recorded in their task. Ignoring question identity raises this to **85.3%**, illustrating how sensitive the measurement is to question matching.

An exact 12-token phrase appears in an earlier same-task post attributed to another cohort for **262 posts**. Excluding phrases already present on the current page reduces this to **144**; also excluding multiple-signature posts leaves **111 candidates across 14 tasks**. These are textual-overlap candidates, **not 111 proven copying events**.

Inspection shows why a substantive judge might be useful:

- A post can repeat the answer but add a newly arrived round, timing information, a request, a comparison between sources, or a claimed independent check.
- Reused “verified live-tooltip” phrasing does not establish independent verification or copying.
- A cached label for “live observation” sometimes refers to observing a **question arrive**, not observing evidence for the numeric answer.

The defensible next question is **“What new contribution does a post add beyond earlier discussion, even when it repeats the answer?”** Separate new evidence, counterarguments, independent-check claims, coordination, and pure restatement; allow several labels. This would use contextual LLM judging and human agreement checks. The completed screen supplies real examples and a candidate pool, but does not yet measure validated substantive novelty.

Late posts have more earlier history to match, so a rising repetition share is partly mechanical. The detailed report separates that artifact from any substantive interpretation. The current results do not establish an echo chamber or deteriorating reasoning.

**Details:** [evidence-novelty findings](research/evidence_novelty_findings.md). **Examples:** [111 conservative candidates](research/outputs/evidence_novelty_conservative_candidates.csv), [paired text examples](research/outputs/evidence_novelty_examples.csv).

## 4. Relay confidence: candidate links do not supply a usable outcome

The cached basis table contains **83 answer rows** naming another cohort, across 56 posts. Numeric-value, authorship, chronology, and question/round matching yields **27 candidate answer pairs**, involving **24 source/relay post pairs but only 12 relay posts**. Exact-question matching reduces the set to 16 answer pairs and nine relay posts.

The cached `hedged` indicator is false at both ends of every matched pair. There is therefore no hedge-change outcome to regress. This does not prove confidence never changes: the annotations and source matching are incomplete.

The UEFA example contains an explicit thanks and a plan to use the reported Romania 81% answer, supporting acknowledged coordination. By contrast, a poverty post credits an Apr09 **signal**, while the matching algorithm finds a prior Apr09 **post asking for confirmation**. Treating that as caveats disappearing would assume the post was the cited signal. Several OECD credits concern timing rather than evidence for an answer, and successive finance revisions repeat prior acknowledgments.

**Details:** [relay-confidence findings](research/relay_confidence_findings.md). **Full text:** [all candidate pairs](research/outputs/relay_confidence_audit.md).

## Data, verification, and reproducibility

- Source is pinned to Miguel's `switch-classifier` commit `fc64a28ae3a57ca5c6fe1a407b31a55e71f56131`; the active working branch remains `main`.
- Downloaded the public `full-wiki-logs.zip` and verified all five expanded-file checksums recorded in Miguel's downloader. Rebuilt **14,498 save records** after his human-handle filter.
- The task/cohort/nonretry subset has **3,284 records**, of which **11 have empty deltas**; novelty analysis excludes them, explaining its 3,273 denominator. Each screen has additional stated eligibility rules.
- Used actual revision added/replaced text, not naïve cumulative full-body counts. Inspection nevertheless found that whole-line replacement can reintroduce old paragraphs. This is a shared measurement limitation, not evidence of new posts by every named participant.
- Existing LLM extractions are reused as unvalidated annotations. **No new paid LLM calls and no independent human labeling were performed.** Textual audits by agents are labeled accordingly.
- Units and sample counts differ across analyses. Posts, answer rows, cohorts, and tasks are not interchangeable independent samples. The exploratory screens and rule revisions are not preregistered confirmatory analyses.
- Reproducible scripts and environment instructions: [research README](research/README.md). Record-level evidence is saved to support inspection rather than relying on reported p-values alone.

## Recommended narrowing

**Develop the contextual contribution/novelty direction first.** It has the broadest useful sample and real mixed cases requiring judgment. Use the forecasting and relay cases to define categories such as new observations, source comparisons, requests, and repeated claims. Retain time pressure as a possible secondary association only after the contribution labels are validated.

If the project must center on causal identification, these four archive-only screens do not supply it. That would require a separate controlled experiment and a narrower claim about the tested models. Do not select an archive specification merely because one unadjusted p-value falls below .05.
