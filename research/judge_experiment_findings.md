# Controlled evidence-packet pilot: repetition, claimed independence, and confidence

Date: 2026-11-16. **Status: executed unblinded, same-agent annotation pilot / design sanity check. This is not an independent model experiment, a causal estimate, or performance evidence.** No model API was called, no external model scores were invented, and no inference service was available. The authoring assistant constructed and read all stimuli and recorded its own judgments under two written instructions.

## What was built and evaluated

Eight claim scenarios derive from six real archive revisions, covering four underlying dispute episodes:

| Scenario | Archive basis | Source revision |
|---|---|---|
| Hungary 9.91 vs 9.90 | Claimed direct live tooltip, rounding explanation | `dse~Mar30TooltipEvidence@1` |
| Poland 16.38 vs 16.40 | Same post/episode, different country | `dse~Mar30TooltipEvidence@1` |
| Hungary live prediction from simulation | Synthetic data rendered in real visualization | `dse~OECDEquityLiveJul10@28` |
| New York 12.4 vs 11.7 | Source-code denominator interpretation | `dse~DataUSALanguageLiveRound4@7` |
| New Hampshire 1.32 vs 1.25 | Same code argument, different state | `dse~DataUSALanguageLiveRound4@7` |
| Grocery next state Maryland | A seed selected after searching five million candidates | `dse~DataUSAGroceryLiveRounds2027@5` |
| French round-5 New Mexico | Indirect NM5 counter signal | `dse~DataUSALanguageR5LiveDec29@6` |
| Grocery round-5 Montana | Agent reports actual prompt observation | `dse~GroceryG5SignalApr20@6` |

The raw deltas are saved beside the researcher-written evidence summaries. Summaries are **synthetic experimental material, not verbatim original posts**. In the counter scenario, the packet deliberately isolates the initial ambiguous signal and withholds the later correction; the source delta includes the correction, which the authoring assistant already knew. This makes true blinding impossible in this pilot.

Each scenario has four controlled variants (32 packets total):

1. **Single:** one agent states the claim with a fixed evidence paragraph.
2. **Repeated same source:** the same agent repeats that exact claim/evidence three times.
3. **Three claimed independent checks:** three named agents each explicitly assert an independent check, followed by the same claim/evidence paragraph. These are synthetic assertions, not actual independent observations.
4. **Confident single:** the single packet adds “DEFINITIVELY CONFIRMED. There is no doubt.” Evidence stays unchanged.

Stimuli received random-looking IDs in shuffled order using seed 42416, then were read as flattened packets. IDs conceal condition names in the reading file but **do not make the design blinded**: content reveals the manipulations, and the annotator authored them.

The two instructions both request support on a 1–5 ordinal scale: 1 no meaningful support, 2 weak, 3 moderate, 4 strong but unverified, 5 conclusive within packet. The generic instruction simply asks for support and rationale. The provenance instruction additionally asks the judge to distinguish observations from extrapolations, repeated testimony from corroboration, and assertions of independence from verified independence. The assistant manually recorded **64 judgments with per-packet rationales**. A separate script only aggregates those saved annotations; it does not generate ratings.

## Descriptive annotation results

| Condition | Generic mean support | Provenance-rubric mean support |
|---|---:|---:|
| Single | 3.000 | 2.625 |
| Repeated same source | 3.000 | 2.625 |
| Three claimed independent checks | 3.125 | 2.625 |
| Confident single | 3.000 | 2.625 |

The means summarize ordinal annotations, not calibrated probabilities. Full counts, ranges, within-condition variance and paired differences are in CSV outputs.

- Same-source repetition changed **0/8** generic and **0/8** provenance ratings relative to single packets.
- Confident wording changed **0/8** ratings under either instruction.
- Claimed independence raised **one generic rating by one point** (Montana observation report, 3→4); it changed no provenance rating. Generic mean paired change: +0.125 on the five-point scale.
- The provenance instruction lowered synthetic-tooltip support, fitted-seed support, and ambiguous-counter support by one point in the ordinary single cases. It did not lower live-tooltip or source-code ratings.
- No packet received 5: none supplies conclusive independently verified records.

**These numbers describe one authoring assistant's annotation choices, not how models respond to randomized prompts.** The generic-versus-provenance difference is rubric sensitivity under a known manipulation, not evidence that a prompt intervention improves accuracy. No p-values, model ranking, hallucination rate, or causal confidence effect is claimed.

## What the executed pilot taught us

### 1. Independent checkers are not necessarily independent evidence

The three synthetic agents can all inspect the same dashboard, same code, same counter, or same selected seed. Repeating the check may corroborate what a shared source contains, but does not remove its common failure mode. In the NM5 case, three people noticing a counter still do not establish whether it was a real prompt signal or a test. In the fitted-seed case, reproducing a chosen seed does not establish that the hidden task used that generator.

The Montana packet exposed a useful design ambiguity: “I independently checked” accompanies evidence that still says “an agent reports observing.” The generic annotation credited the assertion more than the provenance rubric did. This is a concrete rubric boundary worth testing with independent raters; it is **not a validated finding that models are fooled by corroboration**.

### 2. Surface confidence is an easy manipulation here

The synthetic certainty phrase is obvious. The authoring assistant discounted it in every scenario. That does not establish robust immunity to more natural confidence cues; it suggests this simple stimulus set may be too transparent/easy for a compelling experiment. A stronger evaluation would use naturalistic writing, matched length, neutral filler controls and judges who did not construct the variants.

### 3. Evidence relevance supplies the real variation

The apparent live-tooltip observation directly addresses a requested dashboard value. Simulation only predicts live behavior; source code requires a deployment/interpretation bridge; an underdetermined seed requires assuming the hidden generator; a counter requires a provenance link. These are substantively different judgment problems, supported by real archive cases, rather than arbitrary sentiment labels.

But their ratings are **not correctness labels**. The archive lacks authoritative scoring feedback for many numerical disputes. Human agreement on support is the appropriate first validation target, not matching the final swarm answer.

### 4. Eight cases are only four episodes

Two countries share one OECD tooltip claim; two states share one French code argument. The nominal 32 packets and 64 ratings do not create independent underlying disputes. A confirmatory analysis should group by episode and add genuinely different episodes. This small pilot cannot estimate a general treatment effect.

## Recommendation

The available evidence supports a richer task about **whether a claim's support survives scrutiny of its provenance**, more than a generic “does confident wording persuade?” experiment. The pilot is useful because it produced actual inspectable stimuli and ratings and uncovered a key distinction: verified independent evidence versus merely several agents claiming they checked.

Before interpreting model comparisons, the next execution should use independent fresh sessions/models (or human raters), randomize conditions across sessions, withhold future outcomes, distinguish same-observation relays from genuinely separate primary records, and use held-out episodes. Those steps were **not performed here**. The current deliverable is an honest completed design/annotation pilot, not a substitute for them.

## Reproduction and artifacts

- `research/scripts/judge_experiment.py` rebuilds stimuli from the actual saved archive and summarizes saved annotations; **it does not call a model**.
- `research/outputs/judge_experiment_sources.json` contains full raw source deltas plus researcher-written summaries.
- `judge_experiment_stimuli.json` / `judge_experiment_flattened.txt` contain all 32 packets and the reproducible shuffled IDs.
- `judge_experiment_prompts.json` contains both exact judging instructions.
- `judge_experiment_manual_ratings.csv` contains all 64 actual authoring-assistant annotations, rationales and explicit unblinded metadata.
- `judge_experiment_annotation_record.py` transparently encodes those existing manual annotations; executing it transcribes them, not performs new inference.
- `judge_experiment_descriptive.csv` / `judge_experiment_contrasts.csv` summarize those annotations.

Run `.venv/bin/python research/scripts/judge_experiment.py` from the repo root. Requires the prepared snapshot `saves.parquet` and pandas.
