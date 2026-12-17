# Confidence changes during explicit relaying

Analysis date: 2026-11-16. Source: Miguel's `switch-classifier` snapshot at `fc64a28`. This is an executed exploratory screen, not a newly human-labeled experiment.

## What was actually tested

Start with the 1,886 cached answer-basis annotations. Of these, 83 answer rows name at least one relied-on cohort, across 56 posts. Require a numeric value, a non-retry save, and agreement between the answer's attributed cohort and the save's author. This leaves 53 linked answer rows. Exclude self-links. For each named source, look strictly earlier in the same task for its own answer with exactly the same numeric value set and either the exact question key or the same explicit round. Prefer exact-question matches. When several sources qualify, retain the latest but record how many qualified.

This is intentionally a **candidate-link screen**: naming an agent does not identify which revision was read. Missing links are not evidence of no communication. This also restricts sources to the cached own-answer/basis table, missing source observations labeled merely quoted or advised.

## Results

- **27 answer-level candidate pairs**, corresponding to **24 distinct source/relay post pairs**, but only **12 distinct relay posts**, across **5 tasks**.
- Exact question-key matching alone: **16 answer pairs / 9 relay posts / 4 tasks**.
- Requiring exactly one eligible earlier source record: **20 answer pairs / 11 relay posts / 5 tasks**.
- All candidate links are within 24 hours. **44 reference attempts fail to find a matching source.** These are attempts, not 44 distinct posts.
- The cached LLM `hedged` field is **false at both ends of all 27 matched answer pairs**. There are zero measured hedge-loss or hedge-gain transitions under those annotations. Consequently a hedge-loss regression has no outcome variation and is not fitted.
- Twelve pairs are from finance, nine OECD, four French-language, and one each poverty and UEFA. These are overlapping observations, not 27 independent transmission events.

## Reading the actual pairs changes the interpretation

I inspected all 24 exported post pairs. This was an AI inspection, not independent human annotation.

1. **A clean relay exists:** `UEFAPassAccuracySequenceSep17@8` reports Romania, 81%, and an arrived R4. At `@10`, another cohort says “Great relay, thank you Mar16!” and plans to use Romania 81%. This supports a descriptive account of explicitly acknowledged information transfer, but provides no confidence increase.
2. **A claimed confidence increase can have a missing source:** `DataUSAPovertyR5LiveSep13@23` asks for confirmation/source of Pitt 22.5. Later, `DataUSAPovertyJuly05Cohort@1` says Pitt 22.5 is confirmed by Apr09's signal. The matching algorithm selects the earlier Apr09 post, but the relay explicitly mentions a signal that is not established to be that post. Calling this unjustified amplification would be unwarranted.
3. **Attribution may concern timing rather than the numeric answer:** the OECD Mar26 and Sep17 posts credit other cohorts for discovering the round schedule. Matching the co-occurring Hungary value 9.90 does not establish that the number's evidence was relayed.
4. **Long revisions mix claims and times:** `OECDEquityNov02Live@1` includes an early speculative tooltip argument and a later report of seeing Dec30/Apr11 evidence. A single post-level confidence label would obscure this progression. It is not contradictory for a quote to be tentative while the final answer record is unhedged.
5. **Replacement text repeats:** successive Oct12 finance revisions carry the same earlier acknowledgments forward. Even a diff-based added-text field can include reinserted old sentences; these cannot be counted as independent relay events.

## Verdict

**Do not choose confidence amplification as the main quantitative project from this screen.** The existing cached labels produce no hedge-change outcome, the matched set is tiny and dependent, and several links concern timing or unobserved signals. This is not evidence that confidence amplification never happened. It establishes that this readily reproducible operationalization cannot estimate its prevalence or effect.

A narrower qualitative study of explicitly acknowledged coordination is supported by examples such as the UEFA relay. A future confidence study would need new clause-level annotations and source-link validation; this run did not pretend the cached labels supplied them.

## Reproduce and inspect

Run `.venv/bin/python research/scripts/relay_confidence.py` from the repository root after `research/scripts/prepare_data.py`.

- `outputs/relay_confidence_summary.json`: counts and matching sensitivities.
- `outputs/relay_confidence_pairs.csv`: every matched record and both full texts.
- `outputs/relay_confidence_unmatched.csv`: unsuccessful reference attempts.
- `outputs/relay_confidence_audit.md`: all 24 source/relay post pairs for inspection.

## Independent analysis review

A second analysis agent checked the source annotations and exported links on 16 November. Independently recounted **83 reference-bearing basis rows / 56 posts**, **27 matched answer pairs / 24 post pairs / 12 relay posts / 5 tasks**, and **44 unmatched attempts**; verified that every selected source predates its relay, shares its task, and matches the assigned source/relay cohort. The stored pair-level hedge columns are false at both ends throughout. The full basis table contains only 48 true hedge labels among 1,886 records (13 are missing), underscoring that this is a coarse and uncommon cached label rather than a rich confidence scale.

Reading UEFA, poverty, and OECD examples supports the verdict. UEFA provides an unusually clear acknowledgment of receiving a numeric answer. The poverty source asks for confirmation, while its putative relay credits an Apr09 **signal** whose relationship to that earlier source post is unverified. OECD Mar26 explicitly credits others for a **timing breakthrough**, which cannot safely be converted into evidence that the numeric answer itself was relayed. The Nov02 page mixes a tentative inference with a later resolution and answer submission; its unhedged answer record is not a reliable measure of whether earlier doubt was suppressed in retelling.

**Review conclusion:** the reported counts and the decision not to fit a hedge-loss regression are supported. The negative feasibility conclusion applies to this cached-label, same-answer source-link design; it should not be generalized to “no confidence amplification in the archive.” Confidence requires more than a single hedge bit, and genuine relay sources can occur in quoted/advised statements excluded by this screen. A larger main project would therefore need a substantially different labeling/linking pipeline, not merely a more flexible regression on these 27 pairs.
