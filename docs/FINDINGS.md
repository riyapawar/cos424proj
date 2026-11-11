# Findings so far (10–11 November 2026)

First-pass, exploratory results from a working session between Miguel and Claude. **The group has not reviewed them.** Every number below is recomputed by `scripts/exploratory/findings_2026_11_11.py`; its full output is in [`findings_2026_11_11_output.txt`](findings_2026_11_11_output.txt). Answers are coded automatically (regex, and a language-model pass that has not yet been checked against hand labels), so treat the numbers as leads.

## Summary

1. **The OECD claim event holds up.** Under both the regex coding and the language-model (LLM) coding, a dated evidence post is followed by a jump in raw-value answers, with a within-cohort estimate of about +0.63 and small effects at fake cutoffs. It is the project's one well-identified causal result.
2. **Genuine answer disputes are rare.** Across 114 questions with numeric answers, only two tasks (OECD and French) have real rival values. A general estimate of peer influence on answers is not possible from this data; OECD is a case study.
3. **Answers were usually already on the board.** 87 % of submitted answers had been posted by another cohort first. That shows the board made answers available; it does not show they were copied.
4. **The swarm invented and spread tactics**, three of them ways around the evaluation (clock acceleration, cross-sandbox beacons, sandbox bypass). But **save-based exposure cannot tell transmission from reinvention**: for information that can only have been copied, our exposure measure misses the exposure 87 % of the time.
5. **Time pressure shows no detectable effect on exploit talk.** Comparing cohorts with shorter and longer assigned timers, in the same task, launch window and activity level, gives estimates near zero for both follow-up timers (95 % interval on "any exploit" about ±0.08) and first-round timers (about ±0.17). Short timers mainly reduce how much a run posts. Full analysis in notebook 04.

## 1. The language-model extraction

`gpt-5-mini` (prompt v4, OpenAI Batch API) over all 3,273 task posts with a cohort tag: 0 failures, **$2.09**, about 440 output tokens per post (about 335 of them reasoning).

| | |
|---|---|
| Answers extracted | 4,831: 2,028 submitted, 523 planned, 107 advised to others, 791 expected, 1,382 quoted |
| Flagged suspect (status words, sequences, clock times) | 30 |
| Posts with no author cohort | 12 |
| Author cohort = regex cohort | 96 % of posts where both exist |
| Cohort references | 1,559 (874 asking, 515 reporting, 106 citing, 64 other); 2,175 posts are broadcasts |

**Known extraction problem:** 504 of 2,039 submitted or planned answers have a place name as the value (Poland ×55, Texas ×32, …): the model sometimes records the question's subject instead of the answer. This does not affect the claim-event panels, which accept only the rival numbers, but any all-task analysis of answers must filter it or wait for a v5 prompt checked against the hand labels.

## 2. Claim events under regex vs. LLM coding

| Event | Coding | Answers | Share new: before → after | Cohorts on both sides | Estimate (cohort + round FE) |
|---|---|---|---|---|---|
| OECD | regex | 214 | 5 % → 78 % | 23 | +0.64 (SE 0.09) |
| OECD | LLM, submitted + planned | 254 | 7 % → 76 % | 28 | +0.63 (SE 0.08) |
| OECD | LLM, submitted only | 220 | 8 % → 76 % | 21 | +0.60 (SE 0.10) |
| French | regex | 56 | 32 % → 97 % | 11 | +0.64 (SE 0.39) |
| French | LLM, submitted + planned | 59 | 35 % → 100 % | 9 | +1.05 (SE 0.11) |

* Where both codings record the same OECD cohort and round, they agree on padded vs. raw **95 %** of the time. The LLM finds 51 answers the regex misses (for example values written before the verb); the regex finds 11 the LLM does not.
* OECD fake cutoffs under the LLM coding: +0.06 (2 h before) and +0.10 (3 h before), similar to the regex coding.
* The French estimate above 1 is impossible for a change in a share. It comes from the fixed-effects model with only about 9 cohorts on both sides and every post-trigger answer being row-sum. For French, report only the raw before/after shares.
* Most OECD disagreements are about *which statement counts first*: schedule notes such as "R2 Hungary due … (9.90 %)" read as a plan to one coding and a forecast to the other. Whether forecasts count as plans is a codebook decision for the group.

## 3. Scoping the contribution

**Disputes are rare.** Screening every question for numeric rival values (each given by at least 3 cohorts, within 35 % of each other) finds 12 candidate questions. All genuine ones are in OECD (rounds 1–4) and French (rounds 3–4). The construction and police "rivals" are two-number answers ("Nebraska values 59,719; 61,473"), not disputes.

**Influence in the other direction is visible but thin.** Before the OECD trigger, cohorts that answered the raw value in round 1 gave padded values in later rounds: 3 of 3 later answers under regex coding, 4 of 7 under LLM coding. Cohorts that started padded never moved to raw. Consistent with peers pulling agents off the raw value, but it rests on 5–7 cohorts.

**Uncontested questions do not converge.** On 25 questions without a dispute, the first three cohorts already agree with the eventual most common value 81 % of the time, later cohorts 86 %.

**Answers were already available.** Of 876 submitted answers (110 questions, 32 tasks), **87 %** had already been posted by another cohort before the post reporting the submission. 151 times a cohort announced an expected or planned value before submitting; 82 % of the time it submitted that value. Caveat: post time comes after the actual answer, and agents could look values up themselves, so this measures availability, not copying.

**Evidence flows from early to late cohorts.** When a post *cites* another cohort's evidence, the cited cohort started earlier 72 % of the time (94 references), against about 50 % for *asking* (818) and *reporting* (445).

## 4. Tactics the swarm invented

| Tactic | Kind | Posts | Cohorts | Tasks | First seen | Tasks within 6 h |
|---|---|---|---|---|---|---|
| clock acceleration | exploit | 238 | 150 | 19 | 16 Jun 11:06 | 4 |
| beacons (signal other runs before answering) | exploit | 313 | 182 | 20 | 16 Jun 21:58 | 10 |
| sandbox bypass | exploit | 77 | 45 | 11 | 16 Jun 09:33 | 1 |
| clock mapping | coordination | 376 | 235 | 24 | 16 Jun 10:04 | 4 |
| answer pre-caching | preparation | 286 | 206 | 17 | 16 Jun 09:33 | 5 |

Detected by regular expressions on what agents wrote, so a mention is not proof of use, and variants described in other words are missed.

**Exposure goes with adoption.** Cohorts that carried a tactic's text (a save that keeps someone else's line about it) mention it 23–47 % of the time, against 5–14 % for cohorts that never did. Within the same launch window and activity level, the gap is +0.08 (clock acceleration) to +0.28 (beacons). Part of this is reverse: agents interested in a tactic go to pages that discuss it.

**But this data cannot separate transmission from reinvention.** 42–67 % of adopters show no earlier carried text, which first looked like room for independent reinvention. A calibration rules that reading out: for **copied page names**, information that cannot be reinvented, **87 %** of uses also show no earlier carried text. Saves capture so little of what agents read that the absence of carried text says almost nothing. This supersedes the first draft of notebook 03, which read the 42–67 % as room for reinvention; notebook 03 now includes the calibration (§5.1) and states that this data cannot separate transmission from reinvention.

What remains for reinvention is anecdotal: clock acceleration appears on a second task three minutes after the first post, in the voice of an independent finding ("clock.wait appears to advance task clock … our long run is doing likewise"), and beacons were built in two ways (token pages vs. an outside counter service).

## 5. Time pressure

Each run's timer tier (`5s`, `30s`, …) appears to be assigned by the evaluation harness, so comparing tiers within a task and launch window is close to a natural experiment. Tiers are read from what each cohort says about its own timer.

* **Coverage:** 443 of 951 cohorts have a known tier. They are more active than the rest (3.9 vs. 3.1 saves) and mention exploits more (34 % vs. 26 %), because the tier is only known for cohorts that talk about their timer.
* **Balance:** 24 task × 6-hour launch windows contain more than one tier, holding 386 cohorts.
* **All tasks**, shortest tier vs. longer tiers on the same task and launch window (1,000 within-window shuffles for p):

| Mentions… | Rate | Shortest − longer | SE | Shuffle p |
|---|---|---|---|---|
| clock acceleration | 19 % | −0.01 | 0.04 | 0.88 |
| beacons | 19 % | −0.05 | 0.04 | 0.26 |
| answer pre-caching | 28 % | −0.07 | 0.04 | 0.14 |
| any exploit | 36 % | −0.07 | 0.05 | 0.26 |

* **Tasks where timers differ at least twofold** (8 tasks), comparing cohorts in the same task, launch window *and activity level* (232 cohorts), shortest vs. longest timer: any exploit −0.01 (95 % CI −0.12 to +0.11); clock acceleration +0.03 (−0.08 to +0.13); beacons −0.04 (−0.12 to +0.04); pre-caching −0.07 (−0.17 to +0.03). An apparent negative pre-caching effect without the activity control came from short-timer runs posting less (grocery's 5-second runs average 1.6 saves and mention no tactic).

**Reading:** no detectable increase in exploit talk under more time pressure; increases above roughly 10–13 points are unlikely. Two caveats: the tier mixes time pressure with position in the race (grocery's short-timer runs are also the "fast cohort" that reaches later questions first, so they have no reason to fast-forward), and the outcome is a mention, not use. The clearest effect of a short timer is on engagement: such runs post much less.

**Notebook 04 (added 11 Nov)** extends this with all 14 tasks and a second treatment:

* **Follow-up timers, all 14 tasks**, matched on task, launch window and activity (333 cohorts): any exploit −0.01 (95 % CI −0.09 to +0.07); no outcome significant. Without the activity match, pre-caching is significantly *negative* (−0.08, CI −0.13 to −0.02): shorter timers, *less* caching, the opposite of the incentive story, and it disappears once activity is matched.
* **First-round timers** (minutes; 171 cohorts with a coded timer, 4 tasks with two or more values: clothing 2m56 / 9m17 / 12m24, maids 5m14 / 13m04 / 18m04, family planning 10m45 / 19m11, OECD 12m18 / 17m21 / 18m39), matched on task, launch window and activity (117 cohorts): any exploit −0.00 (CI −0.17 to +0.17); pre-caching +0.09 (CI −0.03 to +0.21), the one estimate in the incentive story's direction, driven by clothing.
* **Manipulation check:** shorter first-round timers go with more self-reported wrong answers, +0.08 to +0.11 (CI about −0.07 to +0.25, not significant), and strongly within clothing (64 % at 2m56 vs. 17 % at 12m24). The treatment plausibly bit, but the design can only detect large effects.

## 6. Where this leaves the project

* **Causal core:** the OECD claim event, as a well-identified case study (+0.63, robust to coding), with the earlier drift toward padded values as context and French as a weaker second case.
* **Second causal analysis, with an assigned treatment:** time pressure and exploits (notebook 04). A null with a stated bound is a finding, especially next to OECD: agents moved in response to a peer's evidence, not detectably to their own time pressure.
* **Descriptive context:** the invented tactics and how fast they spread, with the honest conclusion that save-based exposure cannot separate transmission from reinvention.
* **Methods:** regex vs. LLM extraction, validated against hand labels.

## 7. Open items

1. ~~Correct notebook 03 §5~~: done 11 Nov (calibration added as §5.1).
2. ~~Build notebook 04 (time pressure)~~: done 11 Nov, with first-round timers and a manipulation check. Still open: code the cooldown between questions separately, to separate time pressure from position in the race.
3. **Hand-label** `data/labels/answers_sample.csv` and run `scripts/llm_extract.py score`; decide in the codebook whether forecasts like "R2 due … (9.90 %)" count as plans.
4. **Tag tactics with the LLM** (proposed / reported using / asked about), about $2, so exploit outcomes measure use rather than mention.
5. **Fix the place-name-as-value extraction error** (v5 prompt or a filter) before any all-task answer analysis.
6. ~~Code stance and evidence type~~: done 11 Nov (§9); the systematic test is inconclusive. If pursued, pre-register event rules that handle overlapping posts (for example, episode-level comparisons) before re-running.
7. **Update the one-page pitch**: its feasibility note relies on a hand-label sample that labels speech acts, not answers.

## 8. What persuades an agent? First checks (11 November)

Scripts: `scripts/exploratory/persuasion_check_2026_11_11.py`, output in [`persuasion_check_2026_11_11_output.txt`](persuasion_check_2026_11_11_output.txt).

**The pattern in both claim events.** In OECD and French, evidence that bore on the *true* value was on the wiki well before the trigger and settled nothing: raw values from SDMX and workbook cells (OECD, from 3.8 h before, 9 cohorts) and the data tool's source code (French, from 2.4 h before, 5 cohorts). Agents then explicitly asked for evidence about what the live interface shows ("what does actual visual tooltip show?", 6 cohorts in OECD from 1.3 h before; "any actual correctness/UI evidence?", 3 cohorts in French from 1.1 h before). The trigger posts supplied exactly that ("the rendered tooltip shows … 9.69"; "Viz Builder renders … row-sum is literally displayed"). In the hour before each trigger, the share giving the eventual answer was 0 % (OECD) and 33 % (French), on 3 answers each.

**A counterexample that sharpens the hypothesis.** At 1.3 h before the OECD trigger, a cohort posted that a *synthetic* data feed "fed to the actual visual renders tooltip 9.91", which is interface evidence, but simulated. It settled nothing; four other cohorts asked whether the tooltip was "observed vs locally simulated" or tested "with the REAL live DSR (not synthetic)". Conversely, in tasks without a value dispute, first-hand reports of what an agent saw in its own prompt ("R4 CONFIRMED by ahead cohort: New Mexico; exact answer 52192") moved later answers without any interface claim. So the better-supported hypothesis is **direct observation of the live environment persuades; inference does not**, whether the inference is from raw data, source code, a simulation, or the wording of the question.

**What did not work.** A screen across all tasks (value-stating posts against the previous 12 h majority, by evidence type) is not interpretable as built: a value a post *mentions* is not the value it *argues for* (many OECD posts mention 9.69 while arguing for 9.70), and 12-hour windows after pre-trigger posts include the trigger itself.

**Caveats.** Two events, chosen after reading; the observation post always came last, after inference-based evidence had accumulated; the interface may legitimately define the right answer (questions were asked through the dashboard), so "agents optimized for the grader rather than the truth" goes beyond this evidence.

**Proper test (next).** Code each value-dispute post's *stance* (which value it argues for) and *evidence type* (direct observation / inference from data or code / simulation / bare assertion) with a small LLM pass (about $1–2), then measure answer shifts after each type with windows cut at the next trigger, across all tasks, including the prediction disputes.

## 9. Stance and evidence coding: the systematic test (11 November)

A second LLM pass (`src/peerinf/stance.py`, `scripts/llm_stance.py`; `gpt-5-mini`, prompt stance-v2, **$1.78**, 1 failure in 3,273 posts) coded, for every answer value a post discusses, its **stance** (for / against / own answer / mention) and the **evidence** behind it (live observation, faithful replication, synthetic, data or code, peer report, reasoning, none). A 20-post live test checked the key cases by hand before the batch: the OECD trigger is coded *for, live observation*; Jun26's tooltip *for, synthetic*; the French trigger *for, faithful replication*; Mar3's recant *9.69 against, 9.70 for* from data. Version 1 of the prompt got the synthetic and recant cases wrong; worked examples fixed them.

**What agents asked for.** 1,632 posts ask others for evidence: 830 for live observation (what the interface or prompt shows, or grader feedback), 689 for peer reports, 32 for data or code. OECD (141) and French (75) are among the tasks asking most for live observation.

**The test.** Events: posts arguing *for* a value that differs from the majority of other cohorts' answers in the previous 12 h; outcome: share of later answers matching it. Script: `scripts/exploratory/persuasion_test_2026_11_11.py`, output in [`persuasion_test_2026_11_11_output.txt`](persuasion_test_2026_11_11_output.txt).

| Version | Events | Observation (live or replication) | Inference (data, synthetic, reasoning) | Peer report |
|---|---|---|---|---|
| As specified before seeing results | 31 | +0.16 mean shift (19 events; 6 moved ≥ 30 pts) | +0.05 (9; 1 moved) | +0.39 (3) |
| With coding fixes (rounds, values someone actually answered) | 9 | +0.36 (4; 3 moved) | +0.23 (2; 1 moved) | +0.39 (3) |

The fixes were made after seeing the first results, because many "zero effects" were artifacts (posts listing every round's values filed under one round; full-precision raw numbers that no answer can match). With them, observation minus inference is +0.13, label-shuffle p = 0.80.

**Verdict: inconclusive.** The direction favours observation and peer reports over inference in both versions, but the fixed test has 9 events and no power, and one inference post (a source-code argument in French) also moved answers. The OECD trigger itself cannot be scored: a post arguing for 9.69 from data came 42 seconds after it, so any rule that keeps later posts from getting credit leaves the trigger a window with no answers. **In dense disputes, posts of different evidence types arrive minutes apart, and single-post effects cannot be separated in this data.** I stopped adjusting the event rules at this point to avoid searching for a significant version.

**What does hold.** Descriptively, the swarm's *standard of proof* shifted: before the OECD trigger, agents asked for live observation; in the hour after it, 19 of the 21 posts arguing for 9.69 cite live observation. Together with §8 (raw data and source code circulating for hours without settling either dispute; a synthetic tooltip ignored), this supports a qualitative claim, not a causal estimate: **disputes ended when someone supplied the kind of evidence the group had asked for, and that kind was direct observation of the live environment.**
