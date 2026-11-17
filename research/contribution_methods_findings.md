# Contribution measurement: three approaches on the same actual posts

Executed 16 November 2026 against Miguel's switch-classifier snapshot. **The pilot demonstrates substantial variation in what is measured, not a validated accuracy improvement.** A repeated-value screen loses useful coordination and corroboration; a cached “checked” flag also confuses a report of using a value with a newly described check. Contextual labels separate these cases, but are currently one AI's judgments, not gold labels.

## What was run

1. **Mechanical baseline:** mark a post “new” if any cached question–numeric-value pair had not appeared strictly earlier in its task. This uses the earlier full-archive novelty computation and thus includes upstream extraction/question-normalization errors.
2. **Cached evidence baseline:** mark a post if any existing answer annotation has Miguel's `strong_check` flag. This identifies claimed checking, not whether the claim adds anything new.
3. **Contextual multi-axis AI pilot:** inspect the actual current delta, up to two most recent earlier posts matching its question–value pairs, and the most recent earlier same-page post. Rate new evidence content, additional corroboration, counterargument, coordination, restatement, and ambiguity separately; save a rationale for every item.

The pilot's sample membership was selected by code before its contents were inspected for these judgments: **20 posts across 10 tasks**, five in each of four baseline cells (new/old question–value × strong-check/not). Sampling uses seed `20261116`, restricts current text to 100–2,200 characters, prefers task diversity with a cap of three posts per task per cell, and fills if needed. The balanced cells intentionally enrich both disagreement and checking cases; these percentages are not prevalence estimates for the archive. OECD remains prominent because checking labels themselves are concentrated there.

This agent made the contextual judgments directly, without another API call. Baseline cell labels were visible; this is **not blinded, independent, or human-validated**. The counterargument axis was added after sample inspection, with membership unchanged. The saved rubric records that exploratory refinement.

## Observed variation

| Measurement | Positive posts / 20 |
|---|---:|
| Mechanical “any new question–value pair” | 10 |
| Cached `strong_check` | 10 |
| Contextual **new evidence content** | 4 |
| Contextual **additional independent-check claim** | 4 |
| Either of the two evidence axes | 8 |
| Contextual **new counterargument/interpretation challenge** | 3 |
| Contextual **new coordination information/request** | 16 |
| Contextual **pure restatement** | 1 |
| Material ambiguity / missing-context concern | 4 |

Axes overlap: new coordination can accompany evidence or a repeated answer. “Independent-check claim” describes what the author claims, not proof of actual independence.

- The new-value baseline and inclusive contextual evidence label disagree on **10/20 posts**. This partly reflects different constructs, not ten proven baseline mistakes.
- The cached strong-check flag and inclusive contextual evidence label disagree on **2/20 posts**. Both differences are existing checking labels on posts where the context already contained the check and the current post principally reports round arrival/submission.
- Of the ten posts containing **only old question–value pairs**, **four** nevertheless receive an evidence-content/corroboration label, and **nine** add coordination under the pilot rubric.
- Changing “novel evidence” to exclude additional claimed corroboration cuts the contextual evidence count from **8 to 4**. That sensitivity is substantive: the project must decide whether independent corroboration is a contribution rather than quietly treating the definitions as interchangeable.

## Specific cases showing what changes

### C02: a cached check is not necessarily a new check

`dse~OECDEquityLiveAug17Probe@5` says Hungary arrived and the agent answered the raw dashboard value. The earlier same-author `@3` already reports independently verifying the raw querydata and lists the same values. The current post adds arrival/submission/schedule information. Mechanical baseline: new pair; cached label: strong check; contextual judgment: **new coordination, not new evidence**. The “new pair” can reflect round/subject normalization rather than a new substantive value.

### C12: an old answer can gain claimed corroboration

`dse~OECDEquityMay13Live@1` repeats known numbers but describes this cohort independently reproducing the live rendering and keyboard-navigating the labels. Earlier context contains other cohorts' matching results. Contextual label: **additional corroboration claim**, not a new method or new answer. A judge cannot establish whether the independent check really happened.

### C13: a correction concerns provenance rather than the answer's number

`dse~OECDRegionalRecoveryCO2R6Relay@10` contains an acknowledgment that the author's correction came only from XLSX and not a successful live query, and that the filtered PBI result should take priority. This is **new provenance/evidential content and a counterargument/recantation**, even though the numeric values are not new. It also contains multi-author reused text, so attribution is flagged ambiguous.

### C06: a useful question contributes without answering anything

`dse~DataUSATransportEquipmentSequenceJun11@4` asks whether another agent used aggregate Production exports or a destination-filtered map. The contextual labels recognize an **interpretation challenge and targeted clarification**, not fresh numerical evidence. A binary “new answer or redundant” scheme cannot represent this contribution.

### C19: a real restatement case survives contextual inspection

`dse~NYCVeteransSequenceCollabJul03@36` reproduces the preceding same-page `@35` almost verbatim, with an added `F20` marker. It is labeled **restatement only**, unlike ordinary new-cohort timing updates which repeat numbers but change status information.

### C10: retrieval can fail even when a judge is capable

`dse~DataUSAGroceryAug29Live@1` receives no matching earlier context under the exact question–value retrieval rule. Its schedule is interpretable, but global novelty is not. It is marked low-confidence/ambiguous. More reasoning alone cannot recover missing input history.

## What improved, and what remains unproven

The contextual representation captures different kinds of contribution and exposes clear cases in which “repeated number” does not mean “nothing new.” That is a demonstrated **measurement refinement**, not evidence that this model is more accurate than another model, prompt, or human. The contextual judge was not blind, only 20 short posts were selected, and context retrieval inherits the extraction pipeline's errors. Source claims can be false; duplicated revisions can combine several authors or stages. Longer posts and unlinked earlier evidence may alter judgments.

A defensible main study would freeze this multi-axis rubric, validate it with independent human labels, and compare judge models/prompts on the same held-out context packets. The meaningful outcome would be agreement and error patterns on each axis, plus whether whole-discussion contribution trends change under the different annotation schemes. This pilot supplies concrete examples and a reproducible sample, rather than claiming benchmark superiority from self-generated labels.

## Files and reproduction

Run `.venv/bin/python research/scripts/evidence_novelty.py`, then `.venv/bin/python research/scripts/contribution_methods.py` after data preparation. The latter regenerates selection/context and comparison summaries from the saved AI ratings; it does not pretend to rerun a stochastic judge.

- `research/outputs/contribution_methods_items.json` and `.md`: all 20 actual posts with retrieved earlier context and fixed selection cells.
- `research/outputs/contribution_methods_ai_ratings.csv`: per-item axes, confidence, rationale, judge identity.
- `research/outputs/contribution_methods_rubric.md`: exact operational definitions and limitations.
- `research/outputs/contribution_methods_comparison.csv`: merged baseline and contextual ratings.
- `research/outputs/contribution_methods_summary.json`: aggregate counts and disagreements.
