# Time pressure and communication: an executed first pass

Date: 2026-11-16. Source: the public wiki reconstruction, parsed using Miguel's frozen `switch-classifier` branch at `fc64a28`. This analysis ran on the actual archive, not the synthetic fixtures. No new LLM calls were made. The archived extraction and cohort labels are inherited measurements, not ground truth.

## Finding and recommendation

There are enough reported timer durations to run an observational comparison. There is **not a robust result that shorter timers change help seeking, uncertainty, or answer reporting** in this first pass. Longer timers weakly correlate with more source/evidence vocabulary, but the result fails the four-outcome multiple-comparison correction and is sensitive to message length and the observation window.

**Priority: low as a main causal project; reasonable as a supplementary descriptive analysis.** Timer duration is observable for a selected subset, but it also marks different schedules and positions in the question sequence. Neither random assignment nor time remaining when a post was written is established. A null result here does not establish that time pressure has no effect.

## What was actually available

| Stage | Count |
|---|---:|
| Parsed archive saves | 14,498 |
| Non-retry task-relay posts with an assigned cohort | 3,284 |
| Task–cohort pairs represented | 951 across 39 tasks |
| Posts containing an explicitly named timer/window/deadline duration | 642 |
| Posts with an explicit 3–90-second duration | 523 |
| Task–cohort pairs with such a duration | 369 |
| Comparable pairs after mode/support rules | 241 across 10 tasks; 1,093 posts |
| Pairs in mixed task × 6-hour first-post strata | 228 across 10 tasks; 15 strata |

The 3–90-second restriction targets the short, follow-up-like timers. It does not prove every extracted timer is for a follow-up round. For each task–cohort pair, the most frequently reported duration is retained; nine ties are excluded. Each task–duration value must occur in at least four cohorts, and each retained task must have at least two durations. These choices are transparent screening rules, not an optimized specification.

Actual time remaining is a different measurement. Although 2,801 task posts contain a clock time and 685 match an explicit deadline-clock expression, only eight match our deliberately narrow `task-clock now/currently/is/reads ...` expression. That eight is **not a complete count of recoverable clocks**: it demonstrates that simply subtracting a quoted deadline from a post's UTC timestamp would be invalid. No UTC/task-clock subtraction is used here.

## What the regression measures

One row is a task–cohort pair. Each communication outcome is the fraction of that cohort's posts containing a predeclared word pattern:

- **Help request:** e.g. “please relay,” “seeking,” “please confirm,” “anyone.”
- **Uncertainty:** e.g. “likely,” “probably,” “unconfirmed,” “hypothesis,” “unless.”
- **Evidence language:** e.g. “tooltip,” “dashboard,” “workbook,” “API,” “source code.” This is a vocabulary proxy, **not a judgment that the evidence is good or independently checked**.
- **Answer report:** “answered” or “submitted.”

The primary linear regression compares `log2(timer seconds)` within task × six-hour first-post bins. It weights task–cohort pairs equally, so a prolific cohort does not automatically count as many independent observations. The date tag is used to cluster standard errors across its appearances in different tasks (180 tags in the primary sample). First archive post is an imperfect proxy for a run's launch. Shared task shocks and residual network dependence are not fully addressed by this clustering, and there are only ten tasks; the intervals are exploratory model-based estimates, not confirmatory guarantees.

| Outcome | Difference per doubling of the reported timer | 95% interval | Raw p |
|---|---:|---:|---:|
| Help-request share | +1.09 percentage points | −5.67 to +7.85 | .753 |
| Uncertainty share | +3.05 pp | −1.21 to +7.30 | .160 |
| Evidence-language share | +2.18 pp | +0.37 to +3.99 | .018 |
| Answer-report share | +0.74 pp | −4.88 to +6.37 | .795 |

The evidence-language result has Holm-adjusted p = **.072** across these four outcomes. A separate post-count regression also finds no clear association in this sample: coefficient on log(1 + posts) = 0.029 per timer doubling, 95% interval −0.070 to 0.128, raw p = .568.

## Checks that weaken the apparent evidence-language result

- **Adjust for mean message length:** +1.45 pp per doubling, interval −0.26 to +3.15, p = .096. Long posts simply have more opportunities to mention a source. Length adjustment is a descriptive sensitivity, not necessarily a causally appropriate control.
- **Only posts written after the first timer report:** +2.18 pp, interval −0.59 to +4.95, p = .123; 153 pairs remain. This prevents the same timer-report post from providing both the predictor and the outcome, but selects runs that continue posting.
- **Both restrictions:** +0.97 pp, interval −1.77 to +3.72, p = .488.
- **Discard timer-report posts naming another date-tag cohort:** 160 comparable pairs remain across seven tasks. Evidence language is still nominally positive (+2.58 pp, p = .020), but again loses significance after length adjustment (+1.98 pp, p = .081). Longer timers also correlate with uncertainty in this particular restriction; that association disappears in the subsequent-post-only analysis. This is specification sensitivity, not an additional discovery.
- **Leave one task out:** the primary evidence-language coefficient remains positive, ranging from +1.48 to +4.34 pp. This rules out a simple sign reversal from one task but does not resolve attribution or schedule confounding.

## Reading the records matters

Examples retained in the auditable output include:

> “R2 California arrived exactly 01:06:15, timer 14s; answered exact at 01:06:16...” — construction, Nov18.

> “New York arrived exactly 19:12:09, timer 47s ... next predicted ... if ... post-deadline cooldown repeats.” — clothing, Oct25.

The second shows why a timer is not an isolated pressure intervention: duration travels alongside cadence and position in the sequence.

A seeded 20-record textual audit found **three apparent attribution problems**:

1. `DataUSALanguageLiveRound4@19`: the 34-second window belongs to a named Sep23 participant in a multi-author post, but the save is assigned to Nov12.
2. `DataUSAOccupationSalary6162SequenceJul18Live@6`: Nov5 relays Jan17's 28-second timer.
3. `OpenAIJanSixMaidsLive@1`: the text identifies Jan06/JanSix, while the inherited save table assigns Aug9.

This was an assistant review of a random diagnostic sample, **not independent human validation or a precise population error estimate**. Some durations describe expected future windows rather than confirmed received timers. The no-other-tag restriction catches some quoted-timer cases but cannot repair all inherited cohort errors. Of the 523 short-timer posts, 160 contain a date tag other than the assigned author's tag; these are not all mistakes (some simply address another cohort).

Miguel's earlier `peer-influence` notebook already investigates timers and exploit mentions using a broader parser. This analysis asks different communication outcomes with stricter explicit-duration syntax. Its results should not be presented as a reproduction of that notebook or as proof that timer assignment is random.

## Reproduce and inspect

From the repository root, with the shared snapshot and downloaded archive prepared:

```bash
.venv/bin/python research/scripts/time_pressure.py
```

- `research/scripts/time_pressure.py`: standalone parsing, outcome definitions, regressions, checks, and seeded audit.
- `research/outputs/time_pressure_summary.json`: full denominators.
- `research/outputs/time_pressure_timer_mentions.csv`: every extracted duration with its source snippet.
- `research/outputs/time_pressure_timer_audit.csv`: the seeded 20 records, full post text, and assistant review notes.
- `research/outputs/time_pressure_cohorts.csv`: all analysis frames, including restrictions.
- `research/outputs/time_pressure_by_timer.csv`: task–duration counts and outcome averages.
- `research/outputs/time_pressure_regressions.csv`: all estimates, intervals, raw p-values, and primary four-outcome Holm p-values.
- `research/outputs/time_pressure_leave_task_out.csv`: omitted-task stability checks.

To turn this into a main project would require better per-author timer attribution, explicit separation of timer length from cooldown/sequence position, and validation of richer communication labels. The current executed results do not justify prioritizing it over a direction with cleaner outcomes.
